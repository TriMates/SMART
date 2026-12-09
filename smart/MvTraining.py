import imageio
import numpy as np
import torch
from torch.nn import functional as F

EPS = 1e-12


class Trainer():
    def __init__(self, model, optimizer, cont_capacity=None,
                 disc_capacity=None, print_loss_every=50, record_loss_every=100,
                 use_cuda=False, view_num=2, DATA='DATA',
                 pretrain_epochs=200, cluster_weight=1.0,
                 c_to_q_weight=0.1, q_to_c_weight=0.01,
                 recon_weight=1.0,
                 uniform_weight=1.0,
                 infonce_weight=10.0, infonce_temp=0.2,
                 label_contrast_weight=10.0, label_contrast_temp=0.5,
                 knn_pseudo_z_k=5,
                 knn_pseudo_z_temp=0.2,
                 knn_cross_view_z_weight=1.0,
                 temp_init=2.0, temp_final=0.5,
                 alternate_cq_kl_period=10):
        self.model = model
        self.optimizer = optimizer
        self.cont_capacity = cont_capacity
        self.disc_capacity = disc_capacity
        self.print_loss_every = print_loss_every
        self.record_loss_every = record_loss_every
        self.use_cuda = use_cuda
        self.view_num = view_num
        self.DATA = DATA
        self.pretrain_epochs = pretrain_epochs

        self.cluster_weight = cluster_weight
        self.c_to_q_weight = c_to_q_weight
        self.q_to_c_weight = q_to_c_weight
        self.alternate_cq_kl_period = alternate_cq_kl_period
        self.recon_weight = recon_weight
        self.uniform_weight = uniform_weight
        self.infonce_weight = infonce_weight
        self.infonce_temp = infonce_temp
        self.label_contrast_weight = label_contrast_weight
        self.label_contrast_temp = label_contrast_temp
        self.knn_pseudo_z_k = knn_pseudo_z_k
        self.knn_pseudo_z_temp = knn_pseudo_z_temp
        self.knn_cross_view_z_weight = knn_cross_view_z_weight
        self.temp_init = temp_init
        self.temp_final = temp_final
        self.model.temperature = self.temp_init

        if self.model.is_continuous and self.cont_capacity is None:
            raise RuntimeError("Model is continuous but cont_capacity not provided.")
        if self.model.is_discrete and self.disc_capacity is None:
            raise RuntimeError("Model is discrete but disc_capacity not provided.")
        if self.use_cuda:
            self.model.cuda()

        self.num_steps = 0
        self.current_epoch = 0
        self.beta = [1 for _ in range(self.view_num)]
        self.batch_size = None
        self.losses = {
            'loss': [],
            'recon_loss': [],
            'kl_loss': [],
            'mean_total_loss': [],
            'mean_recon_loss': [],
            'mean_kl_loss': [],
            'mean_cluster_loss': [],
            'mean_uniform_loss': [],
            'mean_infonce_loss': [],
            'mean_label_contrast_loss': [],
            'mean_knn_cross_loss': [],
        }
        self.loss_r = [[] for _ in range(self.view_num)]
        self.loss_z = [[] for _ in range(self.view_num)]
        self.loss_c = [[] for _ in range(self.view_num)]

        if self.model.is_continuous:
            self.losses['kl_loss_cont'] = []
            for i in range(self.model.latent_spec['cont']):
                self.losses['kl_loss_cont_' + str(i)] = []

        if self.model.is_discrete:
            self.losses['kl_loss_disc'] = []
            for i in range(len(self.model.latent_spec['disc'])):
                self.losses['kl_loss_disc_' + str(i)] = []

    def train(self, data_loader, epochs=10, save_training_gif=None):
        if save_training_gif is not None:
            training_progress_images = []

        self.batch_size = data_loader.batch_size
        self.model.train()

        for epoch in range(epochs):
            self.current_epoch = epoch
            frac = epoch / max(epochs - 1, 1)
            self.model.temperature = self.temp_init + frac * (self.temp_final - self.temp_init)

            is_pretrain = (epoch < self.pretrain_epochs)
            if epoch == self.pretrain_epochs:
                print("=" * 60)
                print("Pretraining finished, initializing cluster prototypes with KMeans...")
                self._init_cluster_prototypes(data_loader)
                print("Cluster prototypes initialized, entering end-to-end training.")
                print("=" * 60)

            mean_epoch_loss = self._train_epoch(data_loader, use_cluster_loss=not is_pretrain)
            mode = 'pretrain' if is_pretrain else 'end2end'
            cq_mode = self._active_cq_mode(mode)
            avg_total, avg_recon, avg_kl, avg_clu, avg_uniform, avg_infonce, avg_label_contrast, avg_knn_cross = mean_epoch_loss
            print(
                'Epoch {:4d} [{:8s}] cq={:5s} T={:.3f}  total={:.4f}  recon={:.4f}  kl={:.4f}  clu={:.4f}  uniform={:.4f}  infonce={:.4f}  label={:.4f}  knn_cross={:.4f}'.format(
                    epoch + 1, mode, cq_mode, self.model.temperature,
                    avg_total, avg_recon, avg_kl, avg_clu, avg_uniform, avg_infonce,
                    avg_label_contrast, avg_knn_cross))

            self.losses['mean_total_loss'].append(avg_total)
            self.losses['mean_recon_loss'].append(avg_recon)
            self.losses['mean_kl_loss'].append(avg_kl)
            self.losses['mean_cluster_loss'].append(avg_clu)
            self.losses['mean_uniform_loss'].append(avg_uniform)
            self.losses['mean_infonce_loss'].append(avg_infonce)
            self.losses['mean_label_contrast_loss'].append(avg_label_contrast)
            self.losses['mean_knn_cross_loss'].append(avg_knn_cross)

            if save_training_gif is not None:
                viz = save_training_gif[1]
                viz.save_images = False
                img_grid = viz.all_latent_traversals(size=10)
                img_grid = np.transpose(img_grid.numpy(), (1, 2, 0))
                training_progress_images.append(img_grid)

        if save_training_gif is not None:
            imageio.mimsave(save_training_gif[0], training_progress_images, fps=24)

    def _active_cq_weights(self, mode):
        if mode != 'end2end' or self.alternate_cq_kl_period <= 0:
            return self.c_to_q_weight, self.q_to_c_weight

        end2end_epoch = max(self.current_epoch - self.pretrain_epochs, 0)
        phase = (end2end_epoch // self.alternate_cq_kl_period) % 2
        if phase == 0:
            return self.c_to_q_weight, 0.0
        return 0.0, self.q_to_c_weight

    def _active_cq_mode(self, mode):
        if mode != 'end2end':
            return 'none'
        c_to_q_weight, q_to_c_weight = self._active_cq_weights(mode)
        if c_to_q_weight > 0 and q_to_c_weight > 0:
            return 'both'
        if c_to_q_weight > 0:
            return 'C2Q'
        if q_to_c_weight > 0:
            return 'Q2C'
        return 'none'

    def _train_epoch(self, data_loader, use_cluster_loss=False):
        epoch_total = 0.
        epoch_recon = 0.
        epoch_kl = 0.
        epoch_clu = 0.
        epoch_uniform = 0.
        epoch_infonce = 0.
        epoch_label_contrast = 0.
        epoch_knn_cross = 0.
        n_batches = 0

        for batch_idx, Data in enumerate(data_loader):
            total, recon, kl, clu, uniform, infonce, label_contrast, knn_cross = self._train_iteration(
                Data[0:-1], use_cluster_loss=use_cluster_loss)
            epoch_total += total
            epoch_recon += recon
            epoch_kl += kl
            epoch_clu += clu
            epoch_uniform += uniform
            epoch_infonce += infonce
            epoch_label_contrast += label_contrast
            epoch_knn_cross += knn_cross
            n_batches += 1

        n = max(n_batches, 1)
        return (epoch_total / n, epoch_recon / n, epoch_kl / n,
                epoch_clu / n, epoch_uniform / n, epoch_infonce / n,
                epoch_label_contrast / n, epoch_knn_cross / n)

    def _train_iteration(self, data, use_cluster_loss=False):
        self.num_steps += 1
        for i in range(self.view_num):
            if self.use_cuda:
                data[i] = data[i].cuda()

        mode = 'end2end' if use_cluster_loss else 'pretrain'
        self.optimizer.zero_grad()
        out = self.model(data, mode=mode)

        total_loss, recon_loss, kl_loss, clu_loss, uniform_loss, infonce_loss, label_contrast_loss, knn_cross_view_z_loss = \
            self._loss_function(data, out, mode=mode)

        total_loss.backward()
        self.optimizer.step()

        return (total_loss.item(), recon_loss.item(), kl_loss.item(),
                clu_loss.item(), uniform_loss.item(), infonce_loss.item(),
                label_contrast_loss.item(), knn_cross_view_z_loss.item())

    def _init_cluster_prototypes(self, data_loader):
        from sklearn.cluster import KMeans

        self.model.eval()
        all_f = []
        with torch.no_grad():
            for Data in data_loader:
                inputs = []
                for i in range(self.view_num):
                    x = Data[i].cuda() if self.use_cuda else Data[i]
                    inputs.append(x)
                c_list, z_list, _ = self.model.encode_and_sample(inputs)
                f, _, _, _, _ = self.model.fuse(c_list, z_list)
                all_f.append(f.cpu().numpy())

        all_f = np.concatenate(all_f, axis=0)
        n_clusters = self.model.latent_disc_dim
        kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=0)
        kmeans.fit(all_f)
        self.model.cluster_prototypes.data = torch.from_numpy(kmeans.cluster_centers_).float()
        if self.use_cuda:
            self.model.cluster_prototypes.data = self.model.cluster_prototypes.data.cuda()
        self.model.train()

    def _label_contrastive_loss(self, q_i, q_j):
        eps = EPS
        K = q_i.size(1)

        p_i = q_i.sum(dim=0)
        p_i = p_i / (p_i.sum() + eps)
        p_j = q_j.sum(dim=0)
        p_j = p_j / (p_j.sum() + eps)
        balance_loss = (np.log(K) + torch.sum(p_i * torch.log(p_i + eps))) + \
                       (np.log(K) + torch.sum(p_j * torch.log(p_j + eps)))

        q_i = q_i.t()
        q_j = q_j.t()
        q = torch.cat([q_i, q_j], dim=0)
        q = F.normalize(q, dim=1)

        sim = torch.matmul(q, q.t()) / self.label_contrast_temp
        sim_i_j = torch.diag(sim, K)
        sim_j_i = torch.diag(sim, -K)
        positive = torch.cat([sim_i_j, sim_j_i], dim=0).reshape(2 * K, 1)

        mask = torch.ones((2 * K, 2 * K), device=q.device).bool()
        mask.fill_diagonal_(False)
        for k in range(K):
            mask[k, K + k] = False
            mask[K + k, k] = False

        negative = sim[mask].reshape(2 * K, -1)
        logits = torch.cat([positive, negative], dim=1)
        labels = torch.zeros(2 * K, device=q.device).long()
        contrast_loss = F.cross_entropy(logits, labels)

        pos = torch.sum(torch.exp(positive), dim=1)
        neg = torch.sum(torch.exp(negative), dim=1)
        infonce = -torch.log(pos / (pos + neg + eps) + eps).mean()
        infonce = infonce / (2 * K)

        return contrast_loss + balance_loss + 10.0 * infonce

    def _knn_mask_from_z(self, z_i, k=5):
        B = z_i.size(0)
        eye = torch.eye(B, device=z_i.device, dtype=torch.bool)
        if B <= 1:
            return torch.zeros((B, B), device=z_i.device, dtype=torch.bool)

        with torch.no_grad():
            z_i = F.normalize(z_i, dim=-1)
            sim = torch.matmul(z_i, z_i.t()).masked_fill(eye, -float('inf'))
            knn_num = min(k, B - 1)
            knn_idx = torch.topk(sim, k=knn_num, dim=1).indices
            knn_mask = torch.zeros_like(sim, dtype=torch.bool)
            knn_mask.scatter_(1, knn_idx, True)
        return knn_mask

    def _cross_view_knn_z_loss(self, z_list, q_probs, k=5, temp=0.2):
        if self.view_num <= 1:
            return torch.tensor(0.0, device=z_list[0].device)

        B = z_list[0].size(0)
        if B <= 1:
            return torch.tensor(0.0, device=z_list[0].device)

        eye = torch.eye(B, device=z_list[0].device, dtype=torch.bool)
        union_knn_mask = torch.zeros((B, B), device=z_list[0].device, dtype=torch.bool)
        for z_i in z_list:
            union_knn_mask = union_knn_mask | self._knn_mask_from_z(z_i, k=k)
        union_knn_mask = union_knn_mask & (~eye)

        total_loss = torch.tensor(0.0, device=z_list[0].device)
        valid_views = 0
        for vi in range(self.view_num):
            z_i = F.normalize(z_list[vi], dim=-1)
            sim = torch.matmul(z_i, z_i.t()) / temp

            with torch.no_grad():
                pseudo = torch.argmax(q_probs[vi], dim=-1)
                same_label = pseudo.unsqueeze(1).eq(pseudo.unsqueeze(0))
                positive_mask = union_knn_mask & same_label & (~eye)
                candidate_mask = ~eye
                valid_rows = positive_mask.any(dim=1)

            if not torch.any(valid_rows):
                continue

            exp_sim = torch.exp(sim) * candidate_mask.float()
            pos_sum = (exp_sim * positive_mask.float()).sum(dim=1)
            all_sum = exp_sim.sum(dim=1)
            loss = -torch.log((pos_sum[valid_rows] + EPS) / (all_sum[valid_rows] + EPS))
            total_loss = total_loss + loss.mean()
            valid_views += 1

        if valid_views == 0:
            return torch.tensor(0.0, device=z_list[0].device)
        return total_loss / valid_views

    def _loss_function(self, data, out, mode='pretrain'):
        recons = out['recons']
        c_logits = out['c_logits']
        z_mu = out['z_mu']
        z_logvar = out['z_logvar']
        q = out.get('q', None)

        recons_per_view = []
        for i in range(self.view_num):
            r = F.mse_loss(recons[i], data[i].view(recons[i].shape), reduction='mean')
            recons_per_view.append(r)
        recon_loss = sum(recons_per_view) / max(self.view_num, 1)

        kl_disc_list = []
        kl_cont_list = []
        for i in range(self.view_num):
            probs = F.softmax(c_logits[i], dim=-1)
            log_probs = torch.log(probs + EPS)
            H = -torch.sum(probs * log_probs, dim=-1)
            kl_disc_list.append((-H + np.log(self.model.latent_disc_dim)).mean())

            mu, logvar = z_mu[i], z_logvar[i]
            kl_cont_list.append((-0.5 * torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)).mean())

        C_z_max, gamma_z, iters_add_z = self.cont_capacity
        C_c_max, gamma_c, iters_add_c = self.disc_capacity
        step = self.num_steps
        C_z = min(C_z_max, C_z_max * step / iters_add_z)
        C_c = min(C_c_max, C_c_max * step / iters_add_c)

        max_recon = max(r.item() for r in recons_per_view)
        betas = [r / max_recon for r in recons_per_view]
        disc_cap_loss = sum(
            betas[i] * gamma_c * torch.abs(kl_disc_list[i] - C_c)
            for i in range(self.view_num)
        )
        cont_cap_loss = sum(
            betas[i] * gamma_z * torch.abs(kl_cont_list[i] - C_z)
            for i in range(self.view_num)
        )

        uniform_loss = torch.tensor(0.0, device=recons[0].device)
        for i in range(self.view_num):
            probs_i = F.softmax(c_logits[i], dim=-1)
            p_bar = probs_i.mean(dim=0)
            H_batch = -torch.sum(p_bar * torch.log(p_bar + EPS))
            uniform_loss = uniform_loss + (np.log(self.model.latent_disc_dim) - H_batch)

        kl_loss = disc_cap_loss + cont_cap_loss + self.uniform_weight * uniform_loss
        q_probs = [F.softmax(c_logits[i], dim=-1) for i in range(self.view_num)]

        label_contrast_loss = torch.tensor(0.0, device=recons[0].device)
        if self.view_num > 1:
            n_pairs = 0
            for vi in range(self.view_num):
                for vj in range(vi + 1, self.view_num):
                    label_contrast_loss = label_contrast_loss + self._label_contrastive_loss(q_probs[vi], q_probs[vj])
                    n_pairs += 1
            label_contrast_loss = label_contrast_loss / max(n_pairs, 1)

        knn_cross_view_z_loss = torch.tensor(0.0, device=recons[0].device)
        if mode == 'end2end' and self.knn_cross_view_z_weight > 0:
            knn_cross_view_z_loss = self._cross_view_knn_z_loss(
                z_mu,
                [q_i.detach() for q_i in q_probs],
                k=self.knn_pseudo_z_k,
                temp=self.knn_pseudo_z_temp
            )

        infonce_loss = torch.tensor(0.0, device=recons[0].device)
        disc_samples = out.get('disc_samples', None)
        if disc_samples is not None and self.view_num > 1:
            n_pairs = 0
            for vi in range(self.view_num):
                for vj in range(vi + 1, self.view_num):
                    zi = F.normalize(disc_samples[vi], dim=-1)
                    zj = F.normalize(disc_samples[vj], dim=-1)
                    B = zi.size(0)
                    sim = torch.mm(zi, zj.T) / self.infonce_temp
                    labels = torch.arange(B, device=zi.device)
                    loss_ij = F.cross_entropy(sim, labels)
                    loss_ji = F.cross_entropy(sim.T, labels)
                    infonce_loss = infonce_loss + (loss_ij + loss_ji) / 2
                    n_pairs += 1
            infonce_loss = infonce_loss / max(n_pairs, 1)

        total_loss = self.recon_weight * recon_loss + kl_loss \
                     + self.infonce_weight * infonce_loss \
                     + self.label_contrast_weight * label_contrast_loss

        clu_loss = torch.tensor(0.0, device=recons[0].device)
        if mode == 'end2end' and q is not None:
            p = self.model.target_distribution(q).detach()
            dec_loss = torch.sum(p * torch.log(p / (q + EPS) + EPS), dim=-1).mean()

            q_safe = torch.clamp(q, min=EPS)
            q_target = q_safe.detach()
            c_to_q_loss = torch.tensor(0.0, device=recons[0].device)
            q_to_c_loss = torch.tensor(0.0, device=recons[0].device)
            for vi in range(self.view_num):
                c_view = torch.clamp(q_probs[vi], min=EPS)
                c_target = c_view.detach()
                c_to_q_loss = c_to_q_loss + torch.sum(
                    c_target * torch.log(c_target / q_safe), dim=-1).mean()
                q_to_c_loss = q_to_c_loss + torch.sum(
                    q_target * torch.log(q_target / c_view), dim=-1).mean()
            c_to_q_loss = c_to_q_loss / max(self.view_num, 1)
            q_to_c_loss = q_to_c_loss / max(self.view_num, 1)

            active_c_to_q_weight, active_q_to_c_weight = self._active_cq_weights(mode)
            clu_loss = dec_loss \
                       + active_c_to_q_weight * c_to_q_loss \
                       + active_q_to_c_weight * q_to_c_loss
            total_loss = total_loss + self.cluster_weight * clu_loss \
                         + self.knn_cross_view_z_weight * knn_cross_view_z_loss

        return (total_loss, recon_loss, kl_loss, clu_loss, uniform_loss,
                infonce_loss, label_contrast_loss, knn_cross_view_z_loss)

    def _kl_normal_loss(self, mean, logvar):
        kl_values = -0.5 * (1 + logvar - mean.pow(2) - logvar.exp())
        kl_means = torch.mean(kl_values, dim=0)
        kl_loss = torch.sum(kl_means)

        if self.model.training and self.num_steps % self.record_loss_every == 1:
            self.losses['kl_loss_cont'].append(kl_loss.item())
            for i in range(self.model.latent_spec['cont']):
                self.losses['kl_loss_cont_' + str(i)].append(kl_means[i].item())

        return kl_loss

    def _kl_multiple_discrete_loss(self, alphas):
        kl_losses = [self._kl_discrete_loss(alpha) for alpha in alphas]
        kl_loss = torch.sum(torch.cat(kl_losses))

        if self.model.training and self.num_steps % self.record_loss_every == 1:
            self.losses['kl_loss_disc'].append(kl_loss.item())
            for i in range(len(alphas)):
                self.losses['kl_loss_disc_' + str(i)].append(kl_losses[i].item())

        return kl_loss

    def _kl_discrete_loss(self, alpha):
        disc_dim = int(alpha.size()[-1])
        log_dim = torch.Tensor([np.log(disc_dim)])
        if self.use_cuda:
            log_dim = log_dim.cuda()
        neg_entropy = torch.sum(alpha * torch.log(alpha + EPS), dim=1)
        mean_neg_entropy = torch.mean(neg_entropy, dim=0)
        return log_dim + mean_neg_entropy
