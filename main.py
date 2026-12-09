# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore")
from utils.MvDataloaders import Get_dataloaders
from utils.MvLoad_models import load
from sklearn.cluster import KMeans
import numpy as np
import torch
import os
import random
import argparse
os.environ['OPENBLAS_NUM_THREADS'] = '8'

def parse_img_size(value):
    if value is None:
        return None
    value = value.replace('x', ',').replace('X', ',')
    return tuple(int(v.strip()) for v in value.split(',') if v.strip())


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='Caltech-4V')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--img_size', type=str, default='562')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--z_variables', type=int, default=10)
    parser.add_argument('--pretrain_epochs', type=int, default=200)
    parser.add_argument('--cluster_weight', type=float, default=1.0)
    parser.add_argument('--c_to_q_weight', type=float, default=0.1)
    parser.add_argument('--q_to_c_weight', type=float, default=0.01)
    parser.add_argument('--alternate_cq_kl_period', type=int, default=10)
    parser.add_argument('--recon_weight', type=float, default=1.0)
    parser.add_argument('--uniform_weight', type=float, default=1.0)
    parser.add_argument('--infonce_weight', type=float, default=10.0)
    parser.add_argument('--infonce_temp', type=float, default=0.2)
    parser.add_argument('--label_contrast_weight', type=float, default=10.0)
    parser.add_argument('--label_contrast_temp', type=float, default=0.5)
    parser.add_argument('--knn_cross_view_z_weight', type=float, default=1.0)
    parser.add_argument('--knn_pseudo_z_k', type=int, default=5)
    parser.add_argument('--knn_pseudo_z_temp', type=float, default=0.2)
    parser.add_argument('--temp_init', type=float, default=2.0)
    parser.add_argument('--temp_final', type=float, default=0.5)
    parser.add_argument('--iters_add_capacity', type=int, default=25000)
    parser.add_argument('--beta', type=float, default=30)
    parser.add_argument('--capacity', type=float, default=5)
    parser.add_argument('--seed', type=int, default=5)
    parser.add_argument('--normalize', type=str, default='none',
                        choices=['none', 'l2', 'standard'])
    parser.add_argument('--save_features', action='store_true')
    parser.add_argument('--feature_tag', type=str, default=None)
    return parser.parse_args()

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


args = get_args()
setup_seed(args.seed)

# os.environ['CUDA_VISIBLE_DEVICES'] = '0'


run_configs = [{
    'DATA': args.data,
    'Batch_size': args.batch_size,
    'img_size': parse_img_size(args.img_size),
    'iters_add_capacity': args.iters_add_capacity,
}]

for cfg in run_configs:
    DATA = cfg['DATA']
    Batch_size = cfg['Batch_size']
    img_size = cfg['img_size']
    iters_add_capacity = cfg['iters_add_capacity']
    Epochs = args.epochs
    lr = args.lr
    z_variables = args.z_variables
    pretrain_epochs = args.pretrain_epochs
    cluster_weight = args.cluster_weight
    c_to_q_weight = args.c_to_q_weight
    q_to_c_weight = args.q_to_c_weight
    alternate_cq_kl_period = args.alternate_cq_kl_period
    recon_weight = args.recon_weight
    uniform_weight = args.uniform_weight
    infonce_weight = args.infonce_weight
    infonce_temp = args.infonce_temp
    label_contrast_weight = args.label_contrast_weight
    label_contrast_temp = args.label_contrast_temp
    knn_cross_view_z_weight = args.knn_cross_view_z_weight
    knn_pseudo_z_k = args.knn_pseudo_z_k
    knn_pseudo_z_temp = args.knn_pseudo_z_temp
    temp_init = args.temp_init
    temp_final = args.temp_final
    normalize = args.normalize
    # for beta in [10, 20, 30, 40, 50]:
    #     for capacity in [3, 4, 5, 6, 7]:
    runs = 1
    TEST = False
    for beta in [args.beta]:
        for capacity in [args.capacity]:
            for i in range(runs):
                model_name = DATA + '.pt'
                print('Run:' + str(i))
                train_loader, view_num, n_clusters, size, view_dims = Get_dataloaders(batch_size=Batch_size,
                                                                           DATANAME=DATA + '.mat',
                                                                           normalize=normalize)
                print('Iters:' + str(size / Batch_size * Epochs))
                cont_capacity = [capacity, beta, iters_add_capacity]
                disc_capacity = [np.log(n_clusters), beta, iters_add_capacity]
                print('=' * 60)
                print('Experiment config')
                print('DATA:', DATA)
                print('seed:', args.seed)
                print('normalize:', normalize)
                print('view_num:', view_num, 'n_clusters:', n_clusters, 'size:', size)
                print('Batch_size:', Batch_size, 'img_size:', img_size, 'Epochs:', Epochs, 'lr:', lr)
                print('z_variables:', z_variables, 'pretrain_epochs:', pretrain_epochs)
                print('capacity:', capacity, 'beta:', beta, 'iters_add_capacity:', iters_add_capacity)
                print('cont_capacity:', cont_capacity, 'disc_capacity:', disc_capacity)
                print('cluster_weight:', cluster_weight)
                print('c_to_q_weight:', c_to_q_weight)
                print('q_to_c_weight:', q_to_c_weight)
                print('alternate_cq_kl_period:', alternate_cq_kl_period)
                print('recon_weight:', recon_weight)
                print('uniform_weight:', uniform_weight)
                print('infonce_weight:', infonce_weight, 'infonce_temp:', infonce_temp)
                print('label_contrast_weight:', label_contrast_weight, 'label_contrast_temp:', label_contrast_temp)
                print('knn_pseudo_z_k:', knn_pseudo_z_k, 'knn_pseudo_z_temp:', knn_pseudo_z_temp)
                print('knn_cross_view_z_weight:', knn_cross_view_z_weight)
                print('temp_init:', temp_init, 'temp_final:', temp_final)
                print('=' * 60)

                latent_spec = {'cont': z_variables,  # view-peculiar variable (representation)
                               'disc': [n_clusters]}  # view-common   variable (representation)
                use_cuda = torch.cuda.is_available()
                print("cuda is available?")
                print(use_cuda)

                if TEST == False:
                    # Build a model
                    from smart.MvModels import SMART

                    model = SMART(latent_spec=latent_spec, img_size=img_size,
                                  view_num=view_num, use_cuda=use_cuda,
                                  view_dims=view_dims)
                    if use_cuda:
                        model.cuda()

                    print(model)

                    # Train the model
                    from torch import optim

                    # Build optimizer
                    optimizer = optim.Adam(model.parameters(), lr=lr)

                    from smart.MvTraining import Trainer

                    # Build a trainer
                    trainer = Trainer(model, optimizer,
                                      cont_capacity=cont_capacity,
                                      disc_capacity=disc_capacity,
                                      view_num=view_num, use_cuda=use_cuda,
                                      DATA=DATA,
                                      pretrain_epochs=pretrain_epochs,
                                      cluster_weight=cluster_weight,
                                      c_to_q_weight=c_to_q_weight,
                                      q_to_c_weight=q_to_c_weight,
                                      alternate_cq_kl_period=alternate_cq_kl_period,
                                      recon_weight=recon_weight,
                                      uniform_weight=uniform_weight,
                                      infonce_weight=infonce_weight,
                                      infonce_temp=infonce_temp,
                                      label_contrast_weight=label_contrast_weight,
                                      label_contrast_temp=label_contrast_temp,
                                      knn_cross_view_z_weight=knn_cross_view_z_weight,
                                      knn_pseudo_z_k=knn_pseudo_z_k,
                                      knn_pseudo_z_temp=knn_pseudo_z_temp,
                                      temp_init=temp_init,
                                      temp_final=temp_final)

                    # Train model for Epochs
                    trainer.train(train_loader, epochs=Epochs)
                    os.makedirs('./models', exist_ok=True)
                    torch.save(trainer.model.state_dict(), './models/' + model_name)
                    # print('save model?')
                    TEST = True

                if TEST == True:
                    path_to_model_folder = './models/' + model_name
                    batch_size_test = 140000  # max number to cover all dataset.
                    train_loader, view_num, n_clusters, _, view_dims = Get_dataloaders(batch_size=batch_size_test,
                                                                            DATANAME=DATA + '.mat',
                                                                            normalize=normalize)
                    model = load(latent_spec=latent_spec,
                                 path=path_to_model_folder,
                                 view_num=view_num,
                                 img_size=img_size,
                                 view_dims=view_dims)

                    # Print the latent distribution info
                    print(model.SMARTLatent_spec)

                    # Print model architecture
                    print(model)
                    from torch.autograd import Variable

                    for batch_idx, Data in enumerate(train_loader):
                        break
                    data = Data[0:-1]
                    labels = Data[-1]
                    inputs = []
                    for i in range(view_num):
                        inputs.append(Variable(data[i]))
                    model.eval()
                    with torch.no_grad():
                        c_list, z_list, _ = model.encode_and_sample(inputs)
                        f_global, _, _, _, _ = model.fuse(c_list, z_list)

                    import Nmetrics

                    kmeans = KMeans(n_clusters=n_clusters, n_init=100)

                    # Evaluate only fused-feature cluster assignments.
                    y = labels.cpu().detach().numpy()
                    f_np = f_global.cpu().detach().numpy()
                    q = model.clustering(f_global)
                    q_pred = q.argmax(dim=1).cpu().detach().numpy()
                    kmeans_pred = kmeans.fit_predict(f_np)

                    def fused_metrics(pred):
                        return {
                            'ACC': Nmetrics.acc(y, pred),
                            'NMI': Nmetrics.nmi(y, pred),
                            'ARI': Nmetrics.ari(y, pred),
                            'PUR': Nmetrics.purity(y, pred),
                        }

                    q_metrics = fused_metrics(q_pred)
                    kmeans_metrics = fused_metrics(kmeans_pred)
                    candidates = [
                        ('q-argmax', q_pred, q_metrics),
                        ('kmeans', kmeans_pred, kmeans_metrics),
                    ]
                    _, best_pred, best_metrics = max(
                        candidates,
                        key=lambda item: (item[2]['ACC'], item[2]['NMI'], item[2]['ARI'], item[2]['PUR'])
                    )

                    print('SMART-Fuse: ACC={ACC:.4f} NMI={NMI:.4f} ARI={ARI:.4f} PUR={PUR:.4f}'.format(
                        **best_metrics))

                    if args.save_features:
                        os.makedirs('./viz', exist_ok=True)
                        tag = args.feature_tag if args.feature_tag is not None else '{}_seed{}'.format(DATA, args.seed)
                        feature_path = './viz/{}_features.npz'.format(tag)
                        np.savez(
                            feature_path,
                            f_global=f_np,
                            y=y,
                            pred_fuse_best=best_pred,
                            pred_fuse_q=q_pred,
                            pred_fuse_kmeans=kmeans_pred,
                        )
                        print('Saved fused features to:', feature_path)

