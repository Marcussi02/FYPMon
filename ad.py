# import torch



# import argparse
# from os import path
# from typing import List

# import numpy as np
# import torch

# from torch import Tensor
# from tqdm import tqdm

# from data_loader import SingleVideoIter
# from feature_extractor import read_features, to_segments
# from network.anomaly_detector_model import AnomalyDetector
# from network.TorchUtils import get_torch_device
# from utils.load_model import load_models
# from utils.types import Device, FeatureExtractor
# from utils.utils import build_transforms

# filename = './ad-example-videos/Arson031_x264.avi'
# device = get_torch_device()

# def get_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(description="Video Demo For Anomaly Detection")

#     parser.add_argument(
#         "--feature_extractor",
#         required=True,
#         help="path to the 3d model for feature extraction",
#     )
#     parser.add_argument(
#         "--feature_method",
#         default="c3d",
#         choices=["c3d", "mfnet", "r3d101", "r3d152"],
#         help="method to use for feature extraction",
#     )
#     parser.add_argument(
#         "--ad_model", required=True, help="path to the trained AD model"
#     )
#     parser.add_argument(
#         "--n_segments",
#         type=int,
#         default=32,
#         help="number of segments to use for features averaging",
#     )

#     return parser.parse_args()

# def features_extraction(
#     video_path: str,
#     model: FeatureExtractor,
#     device: Device,
#     batch_size: int = 1,
#     frame_stride: int = 1,
#     clip_length: int = 16,
#     n_segments: int = 32,
# ) -> List[np.ndarray]:
#     """Extracts features of the video.The returned features will be returned
#     after averaging over the required number of video segments.

#     :param video_path: path of the video to predict
#     :param model: model to use for feature extraction
#     :param device: device to use for loading data
#     :param batch_size: batch size to use for loading data
#     :param frame_stride: interval between frames to load
#     :param clip_length: number of frames to use for loading each video sample
#     :param n_segments: how many chunks the video should be divided into
#     :param progress_bar: TODO
#     :return: features list (n_segments, feature_dim), usually (32, 4096) as in the original paper
#     """
#     data_loader = SingleVideoIter(
#         clip_length=clip_length,
#         frame_stride=frame_stride,
#         video_path=video_path,
#         video_transform=build_transforms(mode=args.feature_method),
#         return_label=False,
#     )
#     data_iter = torch.utils.data.DataLoader(
#         data_loader,
#         batch_size=batch_size,
#         shuffle=False,
#         num_workers=0,  # 4, # change this part accordingly
#         pin_memory=True,
#     )

#     features = torch.tensor([])  # pylint: disable=not-callable

#     with torch.no_grad():
#         for _, data in tqdm(enumerate(data_iter)):
#             outputs = model(data.to(device)).detach().cpu()
#             features = torch.cat([features, outputs])

#     features = features.numpy()
#     return to_segments(features, n_segments)

# def ad_prediction(model: AnomalyDetector, features: Tensor, device: Device) -> Tensor:
#     """Creates prediction for the given feature vectors.

#     :param model: model to use for anomaly detection
#     :param features: features of the video clips
#     :param device: device to use for loading the features
#     :return: anomaly predictions for the video segments
#     """
#     features = torch.tensor(features).to(device)  # pylint: disable=not-callable
#     with torch.no_grad():
#         preds = model(features)

#     return preds.detach().cpu().numpy().flatten()

# def open_file() -> None:

#     if not path.exists(filename):
#         raise FileNotFoundError("The chosen file does not exist.")

#     features = torch.tensor(
#         features_extraction(
#             video_path=filename,
#             model=feature_extractor,
#             device=device,
#             n_segments=args.n_segments,
#         )
#     )
#     features = torch.tensor(features)

#     _y_pred = ad_prediction(
#         model=anomaly_detector,
#         features=features,
#         device=device,
#     )
#     print(_y_pred)

# if __name__ == "__main__":
#     args = get_args()

#     anomaly_detector, feature_extractor = load_models(
#         args.feature_extractor,
#         args.ad_model,
#         features_method=args.feature_method,
#         device=device
#     )

#     open_file()

import torch



import argparse
from os import path
from typing import List

import numpy as np
import torch

from torch import Tensor
from tqdm import tqdm

from data_loader import SingleVideoIter
from feature_extractor import read_features, to_segments
from network.anomaly_detector_model import AnomalyDetector
from network.TorchUtils import get_torch_device
from utils.load_model import load_models
from utils.types import Device, FeatureExtractor
from utils.utils import build_transforms

import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.dirname(__file__))


filename = './ad-example-videos/Arson031_x264.avi'


def features_extraction(
    video_path: str,
    model: FeatureExtractor,
    device: Device,
    batch_size: int = 1,
    frame_stride: int = 1,
    clip_length: int = 16,
    n_segments: int = 32,
    feature_method: str = 'r3d101',
    progress_bar=None
) -> List[np.ndarray]:
    """Extracts features of the video.The returned features will be returned
    after averaging over the required number of video segments.

    :param video_path: path of the video to predict
    :param model: model to use for feature extraction
    :param device: device to use for loading data
    :param batch_size: batch size to use for loading data
    :param frame_stride: interval between frames to load
    :param clip_length: number of frames to use for loading each video sample
    :param n_segments: how many chunks the video should be divided into
    :param progress_bar: TODO
    :return: features list (n_segments, feature_dim), usually (32, 4096) as in the original paper
    """
    data_loader = SingleVideoIter(
        clip_length=clip_length,
        frame_stride=frame_stride,
        video_path=video_path,
        video_transform=build_transforms(mode=feature_method),
        return_label=False,
    )
    data_iter = torch.utils.data.DataLoader(
        data_loader,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # 4, # change this part accordingly
        pin_memory=True,
    )

    features = torch.tensor([])  # pylint: disable=not-callable

    if progress_bar is not None:
        progress_bar.setRange(0, len(data_iter))
        
    with torch.no_grad():
        for i, data in tqdm(enumerate(data_iter)):
            outputs = model(data.to(device)).detach().cpu()
            features = torch.cat([features, outputs])

            if progress_bar is not None:
                progress_bar.setValue(i + 1)

    features = features.numpy()
    return to_segments(features, n_segments)

def ad_prediction(model: AnomalyDetector, features: Tensor, device: Device) -> Tensor:
    """Creates prediction for the given feature vectors.

    :param model: model to use for anomaly detection
    :param features: features of the video clips
    :param device: device to use for loading the features
    :return: anomaly predictions for the video segments
    """
    features = torch.tensor(features).to(device)  # pylint: disable=not-callable
    with torch.no_grad():
        preds = model(features)

    return preds.detach().cpu().numpy().flatten()

def open_file(
    video_path = './ad-example-videos/Arson031_x264.avi',
    anomaly_detector = None,
    feature_extractor = None,
    features_method = "c3d101",
    n_segments=32,
    device="cpu",
    progress_bar=None) -> None:

    if not path.exists(filename):
        raise FileNotFoundError("The chosen file does not exist.")

    features = torch.tensor(
        features_extraction(
            video_path=video_path,
            model=feature_extractor,
            device=device,
            n_segments=n_segments,
            feature_method=features_method,
            progress_bar=progress_bar
        )
    )
    features = torch.tensor(features)

    _y_pred = ad_prediction(
        model=anomaly_detector,
        features=features,
        device=device,
    )
    print(_y_pred)
    return _y_pred

# if __name__ == "__main__":
#     # args = get_args()

#     feature_extractor_path = './feature-extractor/r3d101_KM_200ep.pth'
#     ad_model_path = './exps/resnet_r3d101_KM_200ep/models/epoch_10.pt'
#     my_feature_method = 'r3d101'
    
#     # anomaly_detector, feature_extractor = load_models(
#     #     args.feature_extractor,
#     #     args.ad_model,
#     #     features_method=args.feature_method,
#     #     device=device
#     # )

#     anomaly_detector, feature_extractor = load_models(
#         feature_extractor_path,
#         ad_model_path,
#         features_method=my_feature_method,
#         device= get_torch_device()
#     )

#     open_file(
#         video_path=filename,
#         anomaly_detector=anomaly_detector,
#         feature_extractor=feature_extractor,
#         features_method=my_feature_method,
#         device = get_torch_device())

