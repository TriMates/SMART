import torch
from smart.MvModels import SMART


def load(view_num=2,
         img_size=(1, 32, 32),
         path='./example-model.pt',
         latent_spec={"disc": [10], "cont": 10},
         view_dims=None):
    """
    Loads a trained model.

    网络类型由 img_size 自动推断：
      img_size=(D,)      → 全连接编解码器
      img_size=(C, H, W) → 卷积编解码器

    Parameters
    ----------
    view_num : int
    img_size : tuple
    path : str
        模型权重文件路径，例如 './models/dataset.pt'
    latent_spec : dict
    view_dims : list or None
        各视图实际输入维度，向量数据时由 Get_dataloaders 提供
    """
    model = SMART(latent_spec=latent_spec, img_size=img_size,
                  view_num=view_num, view_dims=view_dims)
    model.load_state_dict(torch.load(path,
                                     map_location=lambda storage, loc: storage))
    return model
