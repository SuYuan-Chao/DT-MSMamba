import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from functools import partial
from typing import Callable
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_







class PatchEmbed3D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size, patch_size)
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def forward(self, x):
        # x: (B, C, D, H, W) -> (B, Embed_Dim, D/4, H/4, W/4)
        x = self.proj(x)
        # Change to Channel Last: (B, D/4, H/4, W/4, Embed_Dim)
        x = x.permute(0, 2, 3, 4, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x

class PatchMerging3D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(8 * dim)

    def forward(self, x):
        # x: (B, D, H, W, C)
        B, D, H, W, C = x.shape
        # Padding to even size if necessary
        pad_d = (2 - D % 2) % 2
        pad_h = (2 - H % 2) % 2
        pad_w = (2 - W % 2) % 2
        if pad_d or pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))
        
        x0 = x[:, 0::2, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, 0::2, :]
        x3 = x[:, 0::2, 0::2, 1::2, :]
        x4 = x[:, 1::2, 1::2, 0::2, :]
        x5 = x[:, 1::2, 0::2, 1::2, :]
        x6 = x[:, 0::2, 1::2, 1::2, :]
        x7 = x[:, 1::2, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1) 
        x = self.norm(x)
        x = self.reduction(x)
        return x

class PatchExpand3D(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, (dim_scale**3) // 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        x = self.expand(x)
        B, D, H, W, C = x.shape
        x = rearrange(x, 'b d h w (p1 p2 p3 c)-> b (d p1) (h p2) (w p3) c', 
                      p1=self.dim_scale, p2=self.dim_scale, p3=self.dim_scale, 
                      c=C // (self.dim_scale**3))
        x = self.norm(x)
        return x

class FinalPatchExpand_X4_3D(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.expand = nn.Linear(dim, (dim_scale**3) * dim, bias=False)
        self.norm = norm_layer(dim)
        self.dim_scale = dim_scale

    def forward(self, x):
        x = self.expand(x)
        B, D, H, W, C = x.shape
        x = rearrange(x, 'b d h w (p1 p2 p3 c)-> b (d p1) (h p2) (w p3) c', 
                      p1=self.dim_scale, p2=self.dim_scale, p3=self.dim_scale,
                      c=C // (self.dim_scale ** 3))
        x = self.norm(x)
        return x

class SS3D(nn.Module):
    """
    3D Selective Scan Module (Mamba Core)
    """
    def __init__(
            self, d_model, d_state=16, d_conv=3, expand=2, dt_rank="auto", 
            dropout=0., conv_bias=True, bias=False, device=None, dtype=None, **kwargs
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.K = 6  # 6 directions for 3D

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv3d = nn.Conv3d(
            in_channels=self.d_inner, out_channels=self.d_inner, groups=self.d_inner,
            bias=conv_bias, kernel_size=d_conv, padding=(d_conv - 1) // 2, **factory_kwargs
        )
        self.act = nn.SiLU()

        self.x_proj = nn.ModuleList([
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
            for _ in range(self.K)
        ])
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0)) 
        
        self.dt_projs = nn.ModuleList([
            self.dt_init(self.dt_rank, self.d_inner, **factory_kwargs) for _ in range(self.K)
        ])
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0)) 
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0)) 
        del self.dt_projs
        
        self.A_logs = nn.Parameter(torch.randn(self.K * self.d_inner, self.d_state))
        self.Ds = nn.Parameter(torch.ones(self.K * self.d_inner))
        
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    def forward_core(self, x):
        B, C, D, H, W = x.shape
        L = D * H * W
        K = self.K
        
        scan1 = x.view(B, -1, L)
        scan2 = x.permute(0, 1, 2, 4, 3).contiguous().view(B, -1, L)
        scan3 = x.permute(0, 1, 3, 2, 4).contiguous().view(B, -1, L)
        scan4 = x.permute(0, 1, 3, 4, 2).contiguous().view(B, -1, L)
        scan5 = x.permute(0, 1, 4, 2, 3).contiguous().view(B, -1, L)
        scan6 = x.permute(0, 1, 4, 3, 2).contiguous().view(B, -1, L)
        xs = torch.stack([scan1, scan2, scan3, scan4, scan5, scan6], dim=1).view(B, K, -1, L)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        out_y = selective_scan_fn(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias, delta_softplus=True
        ).view(B, K, -1, L)

        y1 = out_y[:, 0].view(B, -1, D, H, W)
        y2 = out_y[:, 1].view(B, -1, D, W, H).permute(0, 1, 2, 4, 3)
        y3 = out_y[:, 2].view(B, -1, H, D, W).permute(0, 1, 3, 2, 4)
        y4 = out_y[:, 3].view(B, -1, H, W, D).permute(0, 1, 4, 2, 3)
        y5 = out_y[:, 4].view(B, -1, W, D, H).permute(0, 1, 3, 4, 2)
        y6 = out_y[:, 5].view(B, -1, W, H, D).permute(0, 1, 4, 3, 2)
        
        y = (y1 + y2 + y3 + y4 + y5 + y6) / K
        y = y.permute(0, 2, 3, 4, 1).contiguous()
        return self.out_norm(y).to(x.dtype)

    def forward(self, x):
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = self.act(self.conv3d(x))
        y = self.forward_core(x)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None: out = self.dropout(out)
        return out

class VSSBlock(nn.Module):
    def __init__(self, hidden_dim, drop_path=0., norm_layer=nn.LayerNorm, attn_drop_rate=0., d_state=16):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS3D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state)
        self.drop_path = DropPath(drop_path)

    def forward(self, input):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        return x

class VSSLayer(nn.Module):
    def __init__(
            self, 
            dim, 
            depth, 
            attn_drop=0., 
            drop_path=0., 
            norm_layer=nn.LayerNorm, 
            downsample=None, 
            use_checkpoint=False, 
            d_state=16, 
            drop=0.,          
            **kwargs       
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)])
        
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        if self.downsample is not None:
            x = self.downsample(x)
            
        return x

class VSSLayer_up(nn.Module):
    def __init__(
            self, 
            dim, 
            depth, 
            attn_drop=0., 
            drop_path=0., 
            norm_layer=nn.LayerNorm, 
            upsample=None, 
            use_checkpoint=False, 
            d_state=16, 
            drop=0.,        
            **kwargs         
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)])

        if True:
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_()
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))

            self.apply(_init_weights)

        if upsample is not None:
            self.upsample = PatchExpand3D(dim, dim_scale=2, norm_layer=norm_layer)
        else:
            self.upsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)

        if self.upsample is not None:
            x = self.upsample(x)

        return x



class VSSM(nn.Module):
    def __init__(self, patch_size=4, in_chans=1, num_classes=4, depths=[2, 2, 2, 2],
                 dims=[96, 192, 384, 768], d_state=16, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True, use_checkpoint=True, final_upsample="expand_first"):
        super(VSSM, self).__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.dims = dims
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.final_upsample = final_upsample

        # 1. Patch Embedding
        self.patch_embed = PatchEmbed3D(patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim,
                                        norm_layer=norm_layer if patch_norm else None)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 2. Encoder
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer(
                dim=int(dims[0] * 2 ** i_layer),
                depth=depths[i_layer],
                d_state=d_state,
                #drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging3D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)


        self.norm = norm_layer(self.num_features)

        self.htb_bottleneck = HTB_3D_Adapter(dim=self.num_features)

        # 4. Decoder & Skip Connections
        self.main_layers_up = nn.ModuleList()
        self.main_concat_back_dim = nn.ModuleList()
        self.aux_layers_up = nn.ModuleList()
        self.aux_concat_back_dim = nn.ModuleList()
        self.skip_attention = nn.ModuleList()

        for i_layer in range(self.num_layers):
            current_dim = int(dims[0] * 2 ** (self.num_layers - 1 - i_layer))
            
            # Skip Connection (MFCA)
            if i_layer > 0:

                self.skip_attention.append(MFCA3D_Adapter(in_channels=current_dim))
            else:
                self.skip_attention.append(nn.Identity())

            # Main Branch Layers
            main_concat_linear = nn.Linear(2 * current_dim, current_dim) if i_layer > 0 else nn.Identity()
            if i_layer == 0:
                main_layer_up = PatchExpand3D(dim=int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)), dim_scale=2, norm_layer=norm_layer)
            else:
                main_layer_up = VSSLayer_up(
                    dim=current_dim, depth=depths[(self.num_layers - 1 - i_layer)],
                    d_state=d_state, drop=drop_rate, attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:(self.num_layers - 1 - i_layer)]):sum(depths[:(self.num_layers - 1 - i_layer) + 1])],
                    norm_layer=norm_layer, upsample=PatchExpand3D if (i_layer < self.num_layers - 1) else None,
                    use_checkpoint=use_checkpoint,
                )
            self.main_layers_up.append(main_layer_up)
            self.main_concat_back_dim.append(main_concat_linear)

            # Aux Branch Layers
            aux_concat_linear = nn.Linear(2 * current_dim, current_dim) if i_layer > 0 else nn.Identity()
            if i_layer == 0:
                aux_layer_up = PatchExpand3D(dim=int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)), dim_scale=2, norm_layer=norm_layer)
            else:
                aux_layer_up = VSSLayer_up(
                    dim=current_dim, depth=depths[(self.num_layers - 1 - i_layer)],
                    d_state=d_state, drop=drop_rate, attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:(self.num_layers - 1 - i_layer)]):sum(depths[:(self.num_layers - 1 - i_layer) + 1])],
                    norm_layer=norm_layer, upsample=PatchExpand3D if (i_layer < self.num_layers - 1) else None,
                    use_checkpoint=use_checkpoint,
                )
            self.aux_layers_up.append(aux_layer_up)
            self.aux_concat_back_dim.append(aux_concat_linear)

        self.main_norm_up = norm_layer(self.embed_dim)
        self.aux_norm_up = norm_layer(self.embed_dim)
        
        self.main_up = FinalPatchExpand_X4_3D(dim_scale=4, dim=self.embed_dim)
        self.main_output = nn.Conv3d(in_channels=self.embed_dim, out_channels=self.num_classes, kernel_size=1, bias=False)
        
        self.aux_up = FinalPatchExpand_X4_3D(dim_scale=4, dim=self.embed_dim)
        self.aux_output = nn.Conv3d(in_channels=self.embed_dim, out_channels=self.num_classes, kernel_size=1, bias=False)

        self.skip_dropout = nn.Dropout(drop_rate)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        # x: (B, C, D, H, W)
        x = self.patch_embed(x) # -> (B, D, H, W, C)
        
        x_downsample = []
        for layer in self.layers:
            x_downsample.append(x)
            x = layer(x)
        
        x = self.norm(x)
        

        x = x.permute(0, 4, 1, 2, 3).contiguous() 
        x = self.htb_bottleneck(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        
        return x, x_downsample

    def _forward_decoder(self, x, x_downsample, decoder_layers, concat_layers, norm_up_layer, use_attention=False):
        for inx, layer_up in enumerate(decoder_layers):
            if inx == 0:
                x = layer_up(x)
            else:
                skip = x_downsample[self.num_layers - 1 - inx]
                if use_attention:
                    # MFCA 同样需要 (B, C, D, H, W)，所以需要 Permute
                    skip = skip.permute(0, 4, 1, 2, 3).contiguous()
                    skip = self.skip_attention[inx](skip)
                    skip = skip.permute(0, 2, 3, 4, 1).contiguous()
                
                if x.shape[1:4] != skip.shape[1:4]:
                    x = x.permute(0, 4, 1, 2, 3)
                    x = F.interpolate(x, size=skip.shape[1:4], mode='trilinear', align_corners=True)
                    x = x.permute(0, 2, 3, 4, 1)
                
                x = torch.cat([x, skip], -1)
                x = concat_layers[inx](x)
                x = layer_up(x)
        x = norm_up_layer(x)
        return x

    def forward(self, x):

        x_bottleneck, x_downsample = self.forward_features(x)
        

        main_feat = self._forward_decoder(x_bottleneck, x_downsample, self.main_layers_up, self.main_concat_back_dim, self.main_norm_up, use_attention=True)

        main_out = self.main_output(self.main_up(main_feat).permute(0, 4, 1, 2, 3))


        aux_downsample = [self.skip_dropout(feat) for feat in x_downsample]
        aux_feat = self._forward_decoder(x_bottleneck, aux_downsample, self.aux_layers_up, self.aux_concat_back_dim, self.aux_norm_up, use_attention=False)
        aux_out = self.aux_output(self.aux_up(aux_feat).permute(0, 4, 1, 2, 3))

        return main_out, aux_out

if __name__ == "__main__":

    model = VSSM(patch_size=4, in_chans=1, num_classes=4, dims=[24, 48, 96, 192]).cuda()
    input_tensor = torch.randn(1, 1, 64, 64, 64).cuda()
    print("Start Forward Pass...")
    main_out, aux_out = model(input_tensor)
    print(f"Main Output: {main_out.shape}")
    print(f"Aux Output: {aux_out.shape}")