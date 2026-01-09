import torch
import torch.nn as nn
import torch.nn.functional as nnf
from .blocks import SingleStreamBlock, EmbedND, MLPEmbedder, timestep_embedding, LastLayer
from einops import rearrange, repeat
from .backbone import UNet2dTimeEmb
import math

class SpatialTransformer(nn.Module):
    """
    [SpatialTransformer] represesents a spatial transformation block
    that uses the output from the UNet to preform an grid_sample
    https://pytorch.org/docs/stable/nn.functional.html#grid-sample
    """

    def __init__(self, size, mode='bilinear'):
        """
        Instiatiate the block
            :param size: size of input to the spatial transformer block
            :param mode: method of interpolation for grid_sampler
        """
        super(SpatialTransformer, self).__init__()

        # Create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)  # y, x, z
        grid = torch.unsqueeze(grid, 0)  # add batch
        grid = grid.type(torch.FloatTensor)
        self.register_buffer('grid', grid)

        self.mode = mode

    def forward(self, src, flow):
        """
        Push the src and flow through the spatial transform block
            :param src: the original moving image
            :param flow: the output from the U-Net
        """
        new_locs = self.grid + flow

        shape = flow.shape[2:]

        # Need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)

def prepare(img, patch_size=2):
    bs, c, h, w = img.shape
    img = rearrange(img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch_size, pw=patch_size)
    if img.shape[0] == 1 and bs > 1:
        img = repeat(img, "1 ... -> bs ...", bs=bs)

    img_ids = torch.zeros(h // patch_size, w // patch_size, 3)
    img_ids[..., 1] = img_ids[..., 1] + torch.arange(h // patch_size)[:, None]
    img_ids[..., 2] = img_ids[..., 2] + torch.arange(w // patch_size)[None, :]
    img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)

    return img, img_ids.to(img.device)

def unpack(x, patch_size, height, width):
    return rearrange(
        x,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=math.ceil(height / patch_size),
        w=math.ceil(width / patch_size),
        ph=patch_size,
        pw=patch_size,
    )

def get_grid(size):
    vectors = [torch.arange(0, s) for s in size]
    grids = torch.meshgrid(vectors)
    grid = torch.stack(grids)  # y, x, z
    grid = torch.unsqueeze(grid, 0)  # add batch
    grid = grid.type(torch.FloatTensor)
    return grid


class CardioODE_Track(nn.Module):
    def __init__(self, size, patch_size, in_channels=2, depths=2, time_emb_dim=32, time_step=7, inverse=True):
        super(CardioODE_Track, self).__init__()
        expand_ratio = 10
        # Create sampling grid
        grid = get_grid(size)
        self.register_buffer('grid', grid)
        self.out_channels = in_channels
        self.mode = 'bilinear'
        self.inverse = inverse
        self.num_heads = 8
        self.height = size[0]
        self.width = size[1]
        self.patch_size = patch_size
        self.hidden_size = in_channels * patch_size * patch_size #128
        pe_dim = self.hidden_size // self.num_heads #16
        self.time_emb_dim = time_emb_dim
        self.time_step = time_step

        axes_dim = [2, 6, 8]
        if sum(axes_dim) != pe_dim:
            raise ValueError(f"Got {axes_dim} but expected positional dim {pe_dim}")
        self.pe_embedder = EmbedND(dim=pe_dim, theta=10000, axes_dim=axes_dim)

        self.time_in = MLPEmbedder(in_dim=time_emb_dim, hidden_dim=self.hidden_size)
        self.num_steps = time_step
        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(self.hidden_size, self.num_heads, mlp_ratio=4)
                for _ in range(depths)
            ]
        )
        self.final_layer = LastLayer(self.hidden_size, self.patch_size, self.out_channels)
        self.transform_layer = nn.Sequential(nn.Conv2d(2, 2, kernel_size=3, stride=1, padding=1, bias=False))


    def forward(self, velocity, timesteps, inverse=False):
        flow = velocity
        if inverse:
            timesteps = timesteps[::-1]
            flow = -flow
        phi = self.grid + flow

        phi = self.grid_normalizer(phi)
        phi_shape = phi.size()
        flows = torch.zeros(len(timesteps), *phi_shape).to(phi)
        flows[0] =  flow

        for i, (t_curr, t_prev) in enumerate(zip(timesteps[:-1], timesteps[1:])):

            phi, v_ids = prepare(phi, self.patch_size)
            phi = self.rf(phi, v_ids, t_curr, t_prev)
            phi = unpack(phi, self.patch_size, self.height, self.width)
            phi = self.transform_layer(phi)
            flows[i + 1] = phi - self.grid_normalizer(self.grid)


        return phi, flows

    def rf(self, phi, v_ids, t_curr, t_prev):
        t_vec = torch.full((phi.shape[0],), t_curr, dtype=phi.dtype, device=phi.device)
        v_pred = self.blocks_forward(phi, t_vec, v_ids)
        phi_mid = phi + (t_prev - t_curr) / 2 * v_pred
        t_vec_mid = torch.full((phi.shape[0],), (t_curr + (t_prev - t_curr) / 2), dtype=phi.dtype,
                               device=phi.device)

        v_pred_mid = self.blocks_forward(phi_mid, t_vec_mid, v_ids)

        first_order = (v_pred_mid - v_pred) / ((t_prev - t_curr) / 2)

        phi = phi + (t_prev - t_curr) * v_pred + 0.5 * (t_prev - t_curr) ** 2 * first_order

        return phi

    def blocks_forward(self, phi, t_vec, v_ids):
        pe = self.pe_embedder(v_ids)
        time_embed = self.time_in(timestep_embedding(t_vec, self.time_emb_dim))
        for block in self.single_blocks:
            phi = block(phi, vec=time_embed, pe=pe)
        phi = self.final_layer(phi, time_embed)
        return phi


    def make_grid(self, flow, grid):
        phi = grid + flow
        phi = self.grid_normalizer(phi)
        return phi

    def grid_normalizer(self, grid):
        new_locs = grid.clone()
        shape = grid.shape[2:]
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]
        return new_locs.permute(0, 3, 1, 2)


class Lagrangian_flow(nn.Module):
    """
    [Lagrangian_flow] is a class representing the computation of Lagrangian flow (v12, v13, v14, ...) from inter frame
    (INF) flow filed (u12, u23, u34, ...)
    v12 = u12
    v13 = v12 + u23 o v12 ('o' is a warping)
    v14 = v13 + u34 o v13
    ...
    """

    def __init__(self, vol_size):
        """
        Instiatiate Lagrangian_flow layer
            :param vol_size: volume size of the atlas
        """
        super(Lagrangian_flow, self).__init__()

        self.spatial_transform = SpatialTransformer(vol_size)

    def forward(self, inf_flow, forward_flow=True):
        """
        Pass input x through forward once
            :param inf_flow: inter frame motion field
        """
        shape = inf_flow.shape
        seq_len = shape[0]
        lag_flow = torch.zeros(shape, device=inf_flow.device)
        lag_flow[0, ::] = inf_flow[0, ::]
        for k in range(1, seq_len):
            if forward_flow:
                src = lag_flow[k - 1, ::].clone()
                sum_flow = inf_flow[k:k + 1, ::]
            else:
                src = inf_flow[k, ::]
                sum_flow = lag_flow[k - 1:k, ::]
            src_x = src[0, ::]
            src_x = src_x.unsqueeze(0)
            src_x = src_x.unsqueeze(0)
            src_y = src[1, ::]
            src_y = src_y.unsqueeze(0)
            src_y = src_y.unsqueeze(0)
            lag_flow_x = self.spatial_transform(src_x, sum_flow)
            lag_flow_y = self.spatial_transform(src_y, sum_flow)
            lag_flow[k, ::] = sum_flow + torch.cat((lag_flow_x, lag_flow_y), dim=1)

        return lag_flow


class Lagrangian_motion_estimate_net(nn.Module):
    """
    [lagrangian_motion_estimate_net] is a class representing the architecture for Lagrangian motion estimation on a time
     sequence which is based on probabilistic diffeomoprhic VoxelMorph with a full sequence of lagrangian motion
     constraints. You may need to modify this code (e.g., number of layers) to suit your project needs.
    """

    def __init__(self, vol_size, patch_size, enc_nf, dec_nf, full_size=True, time_emb_dim=32, int_steps=7, depths=2, inverse=True):
        """
        Instiatiate lagrangian_motion_estimate_net model
            :param vol_size: volume size of the atlas
            :param enc_nf: the number of features maps for encoding stages
            :param dec_nf: the number of features maps for decoding stages
            :param full_size: boolean value full amount of decoding layers
            :param int_steps: the number of integration steps
        """
        super(Lagrangian_motion_estimate_net, self).__init__()

        dim = len(vol_size)

        self.unet_model = UNet2dTimeEmb(in_channels=2, out_channels=2, down_channels=enc_nf,\
                                        up_channels=dec_nf, time_emb_dim=time_emb_dim)
        grid = get_grid(vol_size)
        self.register_buffer('grid', grid)

        self.diffeomorph_transform = CardioODE_Track(size=vol_size, patch_size=patch_size, in_channels=2, depths=depths, \
                                                 time_emb_dim=time_emb_dim, time_step=int_steps, inverse=inverse)

        self.spatial_transform = SpatialTransformer(vol_size)
        self.lag_flow = Lagrangian_flow(vol_size)
        self.lag_regular = True
        self.inverse = inverse
        self.int_steps = int_steps
        scale_factor = torch.tensor(vol_size).view(1, 2, 1, 1) * 1.0
        self.register_buffer('scale_factor', scale_factor)

    def forward(self, src, tgt):
        """
        Pass input x through forward once
            :param src: moving image that we want to shift
            :param tgt: fixed image that we want to shift to
        """
        x = torch.cat([src, tgt], dim=1)
        seq_length = src.size(0)
        frames = torch.arange(seq_length).to(src)
        v = self.unet_model(x, frames)


        timesteps = torch.linspace(0, 1, self.int_steps + 1).tolist()
        inf_phi, inf_flows  = self.diffeomorph_transform(v, timesteps)
        self.grid_norm = self.grid_normalizer(self.grid)
        inf_flow = inf_phi - self.grid_norm

        # image warping
        y_src = self.spatial_transform(src, inf_flow)

        if self.inverse:
            neg_inf_phi, neg_inf_flows = self.diffeomorph_transform(v, timesteps, inverse=self.inverse)
            neg_inf_flow = neg_inf_phi - self.grid_norm

            y_tgt = self.spatial_transform(tgt, neg_inf_flow)

        if self.lag_regular:
            # Lagrangian flow
            lag_flow = self.lag_flow(inf_flow)
            # Warp the reference frame by the Lagrangian flow
            src_0 = src[0, ::]
            shape = src.shape  # seq_length (batch_size), channel, height, width
            seq_length = shape[0]
            src_re = src_0.repeat(seq_length, 1, 1,
                                  1)  # repeat the 1st frame to match other frames contained in a sequence
            src_re = src_re.contiguous()
            lag_y_src = self.spatial_transform(src_re, lag_flow)

            neg_lag_flow = self.lag_flow(neg_inf_flow.flip(0))
            tgt_0 = tgt[-1, ::]
            tgt_re = tgt_0.repeat(seq_length, 1, 1, 1)
            tgt_re = tgt_re.contiguous()
            lag_y_tgt = self.spatial_transform(tgt_re, neg_lag_flow).flip(0)

            if self.inverse:
                return y_src, y_tgt, lag_y_src, lag_y_tgt, inf_flow, neg_inf_flow, lag_flow, neg_lag_flow
            else:
                return y_src, src, lag_y_src, inf_flow, torch.zeros_like(inf_flow), lag_flow
        else:
            return y_src, y_tgt, inf_flow, neg_inf_flow


    def grid_normalizer(self, grid):
        new_locs = grid.clone()
        shape = grid.shape[2:]
        # Need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]
        return new_locs.permute(0, 3, 1, 2)



