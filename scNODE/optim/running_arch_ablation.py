'''
Description:
    Main codes for scNODE and Dummy model training and prediction.

Author:
    Jiaqi Zhang <jiaqi_zhang2@brown.edu>
'''
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import itertools

from model.layer import LinearNet, LinearVAENet
from model.residual_layer import ResidualVAENet, ResidualLinearNet
from optim.layer_arch_ablation import AblationVAENet, AblationDecoder
from model.diff_solver import ODE
from model.dynamic_model import scNODE
from optim.loss_func import SinkhornLoss, MSELoss, NegBinLoss, NonLesionalAlignmentLoss
from benchmark.BenchmarkUtils import sampleGaussian

# =============================================

def constructscNODEModel(
        n_genes, latent_dim,
        enc_latent_list=None, dec_latent_list=None, drift_latent_size=[64],
        latent_enc_act="none", latent_dec_act="relu", drift_act="relu",
        ode_method="euler", architecture="baseline", dropout_p=0.1
):
    '''
    Construct scNODE model.
    :param n_genes (int): Number of genes.
    :param latent_dim (int): Latent diemension.
    :param enc_latent_list (None or list): VAE encoder hidden layer size. Either None indicates no hidden layers or a
                                           list of integers representing size of every hidden layers.
    :param dec_latent_list (None or list): VAE decoder hidden layer size. Either None indicates no hidden layers or a
                                           list of integers representing size of every hidden layers.
    :param drift_latent_size (None or list): ODE solver drift network hidden layer size. Either None indicates no hidden
                                             layers or a list of integers representing size of every hidden layers.
    :param latent_enc_act (str): Activation function for VAE encoder.
    :param latent_dec_act (str): Activation function for VAE decoder.
    :param drift_act (str): Activation function for ODE solver drift network.
    :param ode_method (str): ODE solver method. Default as "euler". See torchdiffeq documentation for more details.
    :param architecture (str): "baseline", "residual", "layernorm", "dropout", or "gelu".
    :param dropout_p (float): Dropout probability for architecture="dropout" only.
    :return: (torch.Model) scNODE model.
    '''
    if architecture not in ("baseline", "residual", "layernorm", "dropout", "gelu"):
        raise ValueError("Unknown architecture: {}".format(architecture))
    if architecture == "residual":
        if not enc_latent_list or not dec_latent_list:
            raise ValueError("Residual encoder/decoder require nonempty hidden size lists")
        encoder_class, decoder_class = ResidualVAENet, ResidualLinearNet
        latent_encoder = encoder_class(n_genes, enc_latent_list, latent_dim, latent_enc_act)
        obs_decoder = decoder_class(latent_dim, dec_latent_list, n_genes, latent_dec_act)
    elif architecture == "baseline":
        latent_encoder = LinearVAENet(n_genes, enc_latent_list, latent_dim, latent_enc_act)
        obs_decoder = LinearNet(latent_dim, dec_latent_list, n_genes, latent_dec_act)
    else:
        if not enc_latent_list or not dec_latent_list:
            raise ValueError("{} requires nonempty encoder and decoder hidden layers".format(architecture))
        latent_encoder = AblationVAENet(
            n_genes, enc_latent_list, latent_dim, latent_enc_act,
            variant=architecture, dropout_p=dropout_p
        )
        obs_decoder = AblationDecoder(
            latent_dim, dec_latent_list, n_genes, latent_dec_act,
            variant=architecture, dropout_p=dropout_p
        )
    diffeq_drift_net = LinearNet(
        input_dim=latent_dim, latent_size_list=drift_latent_size, output_dim=latent_dim, act_name=drift_act
    )  # drift network
    diffeq_decoder = ODE(
        input_dim=latent_dim, drift_net=diffeq_drift_net, ode_method=ode_method
    )  # ODE solver
    latent_ode_model = scNODE(
        input_dim=n_genes,
        latent_dim=latent_dim,
        output_dim=n_genes,
        latent_encoder=latent_encoder,
        diffeq_decoder=diffeq_decoder,
        obs_decoder=obs_decoder
    )
    return latent_ode_model

# =============================================

def scNODETrainWithPreTrain(
        train_data, train_tps, latent_ode_model, latent_coeff, epochs,
        iters, batch_size, lr, pretrain_iters=200, pretrain_lr=1e-3, kl_coeff=0.0,
        recon_loss="mse", blur=0.05, nonlesional_ref=None, align_coeff=0.1, align_tp=None
):
    '''
    Train scNODE model.
    :param train_data (list of torch.FloatTensor): Expression matrices at all training timepoints.
    :param train_tps (torch.FloatTensor): A list of training timepoints indices.
    :param latent_ode_model (torch.Model): scNODE model.
    :param latent_coeff (float): Regularization coefficient (beta).
    :param epochs (int): Training epochs.
    :param iters (int): Number of iterations in each epoch.
    :param batch_size (int): Batch size.
    :param lr (float): Learning rate. We recommend using a small learning rate, e.g., 1e-3.
    :param pretrain_iters (int): Number of pre-training iterations.
    :param pretrain_lr (float): Pre-training learning rate. We recommend using a small learning rate, e.g., 1e-3.
    :param recon_loss (str): Reconstruction loss for VAE pre-training. "mse" (default) or "nb" (Negative Binomial).
        NB is more appropriate for count-based scRNA-seq data; uses a learned per-gene dispersion parameter.
    :param blur (float): Sinkhorn blur hyperparameter for OT loss. Default 0.05. Try 0.01 (less smoothing)
        or 0.5 (more smoothing) as ablations to test sensitivity to distribution matching bandwidth.
    :param nonlesional_ref (torch.FloatTensor or None): Gene expression of non-lesional day-0 cells,
        shape (n_nonlesional_cells, n_genes). If provided, adds an alignment loss pulling predicted
        latents at the final time point toward the non-lesional centroid (targets RQ3).
    :param align_coeff (float): Weight for the non-lesional alignment loss. Default 0.1.
    :param align_tp (float or None): Time point whose predicted latents are pulled toward the non-lesional
        centroid. None keeps the old behaviour (last *training* time point). Pass the end-of-treatment time
        point (e.g. day 14) explicitly: in a forecasting split it is not a training time point, so the ODE
        is integrated on to it just for this loss.
    :return:
        (torch.Model) Trained scNODE model.
        (list) Training Loss at each iteration.
        (torch.FloatTensor): Reconstructed expression at training timepoints.
        (torch.dist.Normal): VAE latent distribution.
        (torch.FloatTensor): Latent variables at training timepoints.
    '''
    # Pre-training the VAE component
    latent_encoder = latent_ode_model.latent_encoder
    obs_decoder = latent_ode_model.obs_decoder
    all_train_data = torch.cat(train_data, dim=0)
    all_train_tps = np.concatenate([np.repeat(t, train_data[i].shape[0]) for i, t in enumerate(train_tps)])
    if pretrain_iters > 0:
        # Ablation: NB loss requires a learnable per-gene dispersion parameter (log scale for positivity).
        # Initialized to 0 so theta=exp(0)=1, a neutral starting point.
        if recon_loss == "nb":
            n_genes = all_train_data.shape[1]
            log_theta = nn.Parameter(torch.zeros(n_genes))
            dim_reduction_params = itertools.chain(
                latent_encoder.parameters(), obs_decoder.parameters(), [log_theta]
            )
        else:
            log_theta = None
            dim_reduction_params = itertools.chain(latent_encoder.parameters(), obs_decoder.parameters())
        dim_reduction_optimizer = torch.optim.Adam(params=dim_reduction_params, lr=pretrain_lr, betas=(0.95, 0.99))
        dim_reduction_pbar = tqdm(range(pretrain_iters), desc="[ Pre-Training ]")
        latent_encoder.train()
        obs_decoder.train()
        dim_reduction_loss_list = []
        for t in dim_reduction_pbar:
            dim_reduction_optimizer.zero_grad()
            latent_mu, latent_std = latent_encoder(all_train_data)
            latent_sample = sampleGaussian(latent_mu, latent_std)
            recon_obs = obs_decoder(latent_sample)
            # Reconstruction loss: MSE (default) or Negative Binomial NLL (ablation)
            if recon_loss == "nb":
                theta = torch.exp(log_theta)
                dim_reduction_loss = NegBinLoss(all_train_data, recon_obs, theta)
            else:
                dim_reduction_loss = MSELoss(all_train_data, recon_obs)
            # KL div between latent dist and N(0, 1)
            kl_div = (latent_std**2 + latent_mu**2 - 2*torch.log(latent_std + 1e-5)).mean()
            kl_div = kl_div * kl_coeff
            vae_loss = dim_reduction_loss + kl_div
            # Backward
            dim_reduction_pbar.set_postfix({"Loss": "{:.3f}".format(vae_loss)})
            dim_reduction_loss_list.append(vae_loss.item())
            vae_loss.backward()
            dim_reduction_optimizer.step()
        #####################################
        # # VAE reconstruction visualization
        # latent_encoder.eval()
        # obs_decoder.eval()
        # latent_mu, latent_std = latent_encoder(all_train_data)
        # latent_sample = sampleGaussian(latent_mu, latent_std)
        # recon_obs = obs_decoder(latent_sample)
        # from plotting.visualization import umapWithPCA, plotUMAPTimePoint
        # true_umap, umap_model, pca_model = umapWithPCA(all_train_data.detach().numpy(), n_neighbors=50, min_dist=0.1, pca_pcs=50)
        # pred_umap = umap_model.transform(pca_model.transform(recon_obs.detach().numpy()))
        # plotUMAPTimePoint(true_umap, pred_umap, all_train_tps, all_train_tps)
        #####################################
    # Train the entire model
    latent_ode_model.latent_encoder = latent_encoder
    latent_ode_model.obs_decoder = obs_decoder
    # Ablation: blur controls Sinkhorn smoothing bandwidth.
    # Lower blur (e.g. 0.01) = sharper matching; higher (e.g. 0.5) = more smoothing.
    scaling = 0.5
    loss_list = []
    optimizer = torch.optim.Adam(params=latent_ode_model.parameters(), lr=lr, betas=(0.95, 0.99))
    latent_ode_model.train()
    for e in range(epochs):
        epoch_pbar = tqdm(range(iters), desc="[ Epoch {} ]".format(e + 1))
        for t in epoch_pbar:
            optimizer.zero_grad()
            recon_obs, first_latent_dist, first_time_true_batch, latent_seq = latent_ode_model(
                train_data, train_tps, batch_size=batch_size)
            encoder_latent_seq = [
                latent_ode_model.vaeReconstruct(
                    [each[np.random.choice(np.arange(each.shape[0]), size=batch_size, replace=(each.shape[0] < batch_size)), :]]
                )[0][0]
                for each in train_data
            ]
            # -----
            # OT loss between true and reconstructed cell sets at each time point
            # Note: we compare the predicted batch with 200 randomly picked true cells, in order to save computational
            #       time. With sufficient number of training iterations, all true cells can be used.
            ot_loss = SinkhornLoss(train_data, recon_obs, blur=blur, scaling=scaling, batch_size=200)
            # Dynamic regularization: Difference between encoder latent and DE latent
            dynamic_reg = SinkhornLoss(encoder_latent_seq, latent_seq, blur=blur, scaling=scaling, batch_size=None)
            loss = ot_loss + latent_coeff * dynamic_reg
            # Ablation: non-lesional alignment loss (RQ3).
            # At each step, encode non-lesional reference cells through the current encoder to get
            # a live centroid, then penalize distance of predicted day-14 latents from that centroid.
            # Non-lesional cells are held out of training data (no leakage), used only as a reference direction.
            align_loss = torch.tensor(0.0)
            if nonlesional_ref is not None:
                nl_mu, _ = latent_ode_model.latent_encoder(nonlesional_ref)
                nl_centroid = nl_mu.mean(dim=0)
                train_tp_list = [float(t) for t in train_tps]
                if align_tp is None:
                    align_latent = latent_seq                           # old behaviour: last training tp
                elif float(align_tp) in train_tp_list:
                    i = train_tp_list.index(float(align_tp))
                    align_latent = latent_seq[:, i:i + 1, :]
                else:
                    # Target tp is not a training tp (e.g. day 14 in forecast_d14): integrate the ODE from
                    # the same initial latents to align_tp.
                    t_ext = torch.tensor([train_tp_list[0], float(align_tp)], dtype=latent_seq.dtype)
                    align_latent = latent_ode_model.diffeq_decoder(latent_seq[:, 0, :], t_ext)[:, -1:, :]
                align_loss = NonLesionalAlignmentLoss(align_latent, nl_centroid, last_tp_idx=-1)
                loss = loss + align_coeff * align_loss
            epoch_pbar.set_postfix(
                {"Loss": "{:.3f} | OT={:.3f}, Dyn={:.3f}, Align={:.3f}".format(
                    loss, ot_loss, dynamic_reg, align_loss)})
            loss.backward()
            optimizer.step()
            loss_list.append([loss.item(), ot_loss.item(), dynamic_reg.item(), align_loss.item()])
    # latent_ODE model prediction
    latent_ode_model.eval()
    recon_obs, first_latent_dist, _, latent_seq = latent_ode_model(train_data, train_tps, batch_size=None)
    return latent_ode_model, loss_list, recon_obs, first_latent_dist, latent_seq


def scNODEPredict(latent_ode_model, first_tp_data, tps, n_cells):
    '''
    scNODE predicts expressions.
    :param latent_ode_model (torch.Model): scNODE model.
    :param first_tp_data (torch.FloatTensor): Expression at the first timepoint.
    :param tps (torch.FloatTensor): A list of timepoints to predict.
    :param n_cells (int): The number of cells to predict at each timepoint.
    :param batch_size (None or int): Either None indicates predicting in a whole or an integer representing predicting
                                     batch-wise to save computational costs. Default as None.
    :return: (torch.FloatTensor) Predicted expression with the shape of (# cells, # tps, # genes).
    '''
    latent_ode_model.eval()
    _, _, all_pred_data = latent_ode_model.predict(first_tp_data, tps, n_cells=n_cells)
    all_pred_data = all_pred_data.detach().numpy()  # (# cells, # tps, # genes)
    return all_pred_data

