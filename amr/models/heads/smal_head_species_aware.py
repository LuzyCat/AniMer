"""
Species-Aware SMAL Head
원본 smal_head.py를 확장하여 동물 종/과 정보를 활용하는 버전

주요 개선사항:
1. Species embedding layer 추가
2. Shape prior를 활용한 beta 초기화
3. Species-conditioned shape decoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import einops
import pickle as pkl
from ...utils.geometry import rot6d_to_rotmat, aa_to_rotmat
from ..components.pose_transformer import TransformerDecoder


def build_smal_head(cfg):
    """Factory function for building SMAL heads"""
    smal_head_type = cfg.MODEL.SMAL_HEAD.get('TYPE', 'amr')
    if smal_head_type == 'transformer_decoder':
        return SMALTransformerDecoderHead(cfg)
    elif smal_head_type == 'species_aware':
        return SpeciesAwareSMALHead(cfg)
    else:
        raise ValueError('Unknown SMAL head type: {}'.format(smal_head_type))


class SpeciesAwareSMALHead(nn.Module):
    """
    Species-aware SMAL Transformer decoder

    동물 종 정보를 활용하여 더 정확한 shape/pose 예측
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.joint_rep_type = cfg.MODEL.SMAL_HEAD.get('JOINT_REP', '6d')
        self.joint_rep_dim = {'6d': 6, 'aa': 3}[self.joint_rep_type]
        npose = self.joint_rep_dim * (cfg.SMAL.NUM_JOINTS + 1)
        self.npose = npose
        self.input_is_mean_shape = cfg.MODEL.SMAL_HEAD.get('TRANSFORMER_INPUT', 'zero') == 'mean_shape'

        # Species embedding configuration
        self.num_species = cfg.MODEL.SMAL_HEAD.get('NUM_SPECIES', 5)  # 5 families by default
        self.species_emb_dim = cfg.MODEL.SMAL_HEAD.get('SPECIES_EMB_DIM', 256)
        self.use_species_emb = cfg.MODEL.SMAL_HEAD.get('USE_SPECIES_EMB', True)

        # Species embedding layer
        if self.use_species_emb:
            self.species_embedding = nn.Embedding(
                num_embeddings=self.num_species,
                embedding_dim=self.species_emb_dim
            )
            nn.init.normal_(self.species_embedding.weight, mean=0.0, std=0.02)

        # Transformer decoder
        transformer_args = dict(
            num_tokens=1,
            token_dim=(npose + 10 + 3) if self.input_is_mean_shape else 1,
            dim=1024,
        )
        transformer_args = {**transformer_args, **dict(cfg.MODEL.SMAL_HEAD.TRANSFORMER_DECODER)}

        self.transformer = TransformerDecoder(**transformer_args)
        dim = transformer_args['dim']

        # Decoders
        self.decpose = nn.Linear(dim, npose)

        # Species-aware shape decoder
        if self.use_species_emb:
            self.decshape = nn.Linear(dim + self.species_emb_dim, 41)
        else:
            self.decshape = nn.Linear(dim, 41)

        self.deccam = nn.Linear(dim, 3)

        # Xavier initialization
        if cfg.MODEL.SMAL_HEAD.get('INIT_DECODER_XAVIER', False):
            nn.init.xavier_uniform_(self.decpose.weight, gain=0.01)
            nn.init.xavier_uniform_(self.decshape.weight, gain=0.01)
            nn.init.xavier_uniform_(self.deccam.weight, gain=0.01)

        # Default initialization (will be overridden by species-specific priors)
        init_pose = torch.zeros(size=(1, npose), dtype=torch.float32)
        init_betas = torch.zeros(size=(1, 41), dtype=torch.float32)
        init_cam = torch.tensor([[0.9, 0, 0]], dtype=torch.float32)
        self.register_buffer('init_pose', init_pose)
        self.register_buffer('init_betas', init_betas)
        self.register_buffer('init_cam', init_cam)

        # Load species-specific shape priors
        self._load_shape_priors(cfg)

    def _load_shape_priors(self, cfg):
        """Load species-specific shape priors (mean betas per family)"""
        prior_path = cfg.MODEL.SMAL_HEAD.get(
            'SHAPE_PRIOR_PATH',
            'data/smal/my_smpl_data_00781_4_all.pkl'
        )

        try:
            with open(prior_path, 'rb') as f:
                data = pkl.load(f, encoding='latin1')

            # cluster_means: [5, 41] - mean betas for each family
            # cluster_cov: [5, 41, 41] - covariance for each family
            cluster_means = torch.tensor(data['cluster_means'], dtype=torch.float32)
            cluster_cov = torch.tensor(data['cluster_cov'], dtype=torch.float32)

            self.register_buffer('cluster_means', cluster_means)
            self.register_buffer('cluster_cov', cluster_cov)
            self.has_shape_priors = True

            print(f"Loaded shape priors for {cluster_means.shape[0]} species families")
        except Exception as e:
            print(f"Warning: Could not load shape priors from {prior_path}: {e}")
            self.has_shape_priors = False

    def get_species_init_betas(self, species_ids):
        """
        Get species-specific beta initialization

        Args:
            species_ids: [B] tensor of species category IDs (0-4)

        Returns:
            init_betas: [B, 41] species-specific mean betas
        """
        if not self.has_shape_priors:
            return self.init_betas.expand(species_ids.shape[0], -1)

        # Use cluster means as initialization
        init_betas = self.cluster_means[species_ids.long()]
        return init_betas

    def forward(self, x, species_ids=None, **kwargs):
        """
        Forward pass with optional species conditioning

        Args:
            x: [B, C, H, W] image features from backbone
            species_ids: [B] optional species category IDs (0-4)
                        If None, uses default initialization

        Returns:
            pred_smal_params: dict with 'global_orient', 'pose', 'betas'
            pred_cam: [B, 3] camera parameters
            pred_smal_params_list: dict of intermediate predictions
        """
        batch_size = x.shape[0]

        # vit pretrained backbone is channel-first. Change to token-first
        x = einops.rearrange(x, 'b c h w -> b (h w) c')

        # Initialize parameters
        init_pose = self.init_pose.expand(batch_size, -1)
        init_cam = self.init_cam.expand(batch_size, -1)

        # Species-specific beta initialization
        if species_ids is not None and self.has_shape_priors:
            init_betas = self.get_species_init_betas(species_ids)
        else:
            init_betas = self.init_betas.expand(batch_size, -1)

        # Get species embeddings if available
        if self.use_species_emb and species_ids is not None:
            species_emb = self.species_embedding(species_ids.long())  # [B, species_emb_dim]
        else:
            species_emb = None

        # Iterative refinement
        pred_pose = init_pose
        pred_betas = init_betas
        pred_cam = init_cam
        pred_pose_list = []
        pred_betas_list = []
        pred_cam_list = []

        for i in range(self.cfg.MODEL.SMAL_HEAD.get('IEF_ITERS', 3)):
            # Input token to transformer
            if self.input_is_mean_shape:
                token = torch.cat([pred_pose, pred_betas, pred_cam], dim=1)[:, None, :]
            else:
                token = torch.zeros(batch_size, 1, 1).to(x.device)

            # Pass through transformer
            token_out = self.transformer(token, context=x)
            token_out = token_out.squeeze(1)  # (B, C)

            # Decode pose and camera
            pred_pose = self.decpose(token_out) + pred_pose
            pred_cam = self.deccam(token_out) + pred_cam

            # Species-conditioned shape decoding
            if self.use_species_emb and species_emb is not None:
                # Concatenate species embedding with transformer output
                token_out_species = torch.cat([token_out, species_emb], dim=1)
                pred_betas = self.decshape(token_out_species) + pred_betas
            else:
                pred_betas = self.decshape(token_out) + pred_betas

            pred_pose_list.append(pred_pose)
            pred_betas_list.append(pred_betas)
            pred_cam_list.append(pred_cam)

        # Convert joint representation -> rotation matrix
        joint_conversion_fn = {
            '6d': rot6d_to_rotmat,
            'aa': lambda x: aa_to_rotmat(x.view(-1, 3).contiguous())
        }[self.joint_rep_type]

        # Prepare outputs
        pred_smal_params_list = {}
        pred_smal_params_list['pose'] = torch.cat(
            [joint_conversion_fn(pbp).view(batch_size, -1, 3, 3)[:, 1:, :, :]
             for pbp in pred_pose_list], dim=0
        )
        pred_smal_params_list['betas'] = torch.cat(pred_betas_list, dim=0)
        pred_smal_params_list['cam'] = torch.cat(pred_cam_list, dim=0)

        pred_pose = joint_conversion_fn(pred_pose).view(
            batch_size, self.cfg.SMAL.NUM_JOINTS + 1, 3, 3
        )

        pred_smal_params = {
            'global_orient': pred_pose[:, [0]],
            'pose': pred_pose[:, 1:],
            'betas': pred_betas,
        }

        return pred_smal_params, pred_cam, pred_smal_params_list


class SMALTransformerDecoderHead(nn.Module):
    """
    Original Cross-attention based SMAL Transformer decoder
    (Kept for backward compatibility)
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.joint_rep_type = cfg.MODEL.SMAL_HEAD.get('JOINT_REP', '6d')
        self.joint_rep_dim = {'6d': 6, 'aa': 3}[self.joint_rep_type]
        npose = self.joint_rep_dim * (cfg.SMAL.NUM_JOINTS + 1)
        self.npose = npose
        self.input_is_mean_shape = cfg.MODEL.SMAL_HEAD.get('TRANSFORMER_INPUT', 'zero') == 'mean_shape'
        transformer_args = dict(
            num_tokens=1,
            token_dim=(npose + 10 + 3) if self.input_is_mean_shape else 1,
            dim=1024,
        )
        transformer_args = {**transformer_args, **dict(cfg.MODEL.SMAL_HEAD.TRANSFORMER_DECODER)}

        self.transformer = TransformerDecoder(
            **transformer_args
        )
        dim = transformer_args['dim']
        self.decpose = nn.Linear(dim, npose)
        self.decshape = nn.Linear(dim, 41)
        self.deccam = nn.Linear(dim, 3)

        if cfg.MODEL.SMAL_HEAD.get('INIT_DECODER_XAVIER', False):
            nn.init.xavier_uniform_(self.decpose.weight, gain=0.01)
            nn.init.xavier_uniform_(self.decshape.weight, gain=0.01)
            nn.init.xavier_uniform_(self.deccam.weight, gain=0.01)

        init_pose = torch.zeros(size=(1, npose), dtype=torch.float32)
        init_betas = torch.zeros(size=(1, 41), dtype=torch.float32)
        init_cam = torch.tensor([[0.9, 0, 0]], dtype=torch.float32)
        self.register_buffer('init_pose', init_pose)
        self.register_buffer('init_betas', init_betas)
        self.register_buffer('init_cam', init_cam)

    def forward(self, x, **kwargs):
        batch_size = x.shape[0]
        x = einops.rearrange(x, 'b c h w -> b (h w) c')

        init_pose = self.init_pose.expand(batch_size, -1)
        init_betas = self.init_betas.expand(batch_size, -1)
        init_cam = self.init_cam.expand(batch_size, -1)

        pred_pose = init_pose
        pred_betas = init_betas
        pred_cam = init_cam
        pred_pose_list = []
        pred_betas_list = []
        pred_cam_list = []
        for i in range(self.cfg.MODEL.SMAL_HEAD.get('IEF_ITERS', 3)):
            if self.input_is_mean_shape:
                token = torch.cat([pred_pose, pred_betas, pred_cam], dim=1)[:, None, :]
            else:
                token = torch.zeros(batch_size, 1, 1).to(x.device)

            token_out = self.transformer(token, context=x)
            token_out = token_out.squeeze(1)

            pred_pose = self.decpose(token_out) + pred_pose
            pred_betas = self.decshape(token_out) + pred_betas
            pred_cam = self.deccam(token_out) + pred_cam
            pred_pose_list.append(pred_pose)
            pred_betas_list.append(pred_betas)
            pred_cam_list.append(pred_cam)

        joint_conversion_fn = {
            '6d': rot6d_to_rotmat,
            'aa': lambda x: aa_to_rotmat(x.view(-1, 3).contiguous())
        }[self.joint_rep_type]

        pred_smal_params_list = {}
        pred_smal_params_list['pose'] = torch.cat(
            [joint_conversion_fn(pbp).view(batch_size, -1, 3, 3)[:, 1:, :, :] for pbp in pred_pose_list], dim=0)
        pred_smal_params_list['betas'] = torch.cat(pred_betas_list, dim=0)
        pred_smal_params_list['cam'] = torch.cat(pred_cam_list, dim=0)
        pred_pose = joint_conversion_fn(pred_pose).view(batch_size, self.cfg.SMAL.NUM_JOINTS + 1, 3, 3)

        pred_smal_params = {'global_orient': pred_pose[:, [0]],
                            'pose': pred_pose[:, 1:],
                            'betas': pred_betas,
                            }
        return pred_smal_params, pred_cam, pred_smal_params_list
