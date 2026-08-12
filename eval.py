import os
import cv2
import json
import numpy as np
import torch
import time
from PIL import Image
from torchvision import transforms
from models import FMANet
from utils.unet_dataset import read_tiff
from osgeo import gdal
from metrics import eval_metrics
from train import toString


def read_label(filename):
    dataset = gdal.Open(filename)  # 打开文件
    im_width = dataset.RasterXSize  # 栅格矩阵的列数
    im_height = dataset.RasterYSize  # 栅格矩阵的行数
    im_data = dataset.ReadAsArray(0, 0, im_width, im_height)  # 读取数据
    del dataset
    return im_data


def eval(config):
    device = torch.device('cuda:0')
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    selected = config['train_model']['model'][config['train_model']['select']]
    if selected == 'FMANet':
        model = FMANet.FMANet(num_class=config['num_classes'])


    check_point = os.path.join(config['save_model']['save_path'], selected + '_yanxing_7.pth')
    model.load_state_dict(torch.load(check_point), False)
    model.cuda()
    model.eval()

    conf_matrix_test = np.zeros((config['num_classes'], config['num_classes']))
    correct_sum = 0.0
    labeled_sum = 0.0
    inter_sum = 0.0
    unoin_sum = 0.0
    pixelAcc = 0.0
    mIoU = 0.0
    class_precision = np.zeros(config['num_classes'])
    class_recall = np.zeros(config['num_classes'])
    class_f1 = np.zeros(config['num_classes'])

    total_time = 0.0
    total_images = 0

    with open(config['img_txt'], 'r', encoding='utf-8') as f:
        for line in f.readlines():
            image_1_name, label_name = line.strip().split()
            root_dir = ''
            image_1_name = os.path.join(root_dir, image_1_name)
            label_name = os.path.join(root_dir, label_name)
            label = torch.from_numpy(np.asarray(read_label(label_name), dtype=np.int32)).long().cuda()

            image1 = read_tiff(image_1_name, train=True)
            image1 = np.array(image1)
            image1 = np.transpose(image1, (1, 2, 0))
            image1 = transforms.ToTensor()(image1)
            image1 = image1.to(torch.float32).cuda()
            image1 = image1.unsqueeze(0)

            torch.cuda.synchronize()
            start_time = time.time()
            output = model(image1)
            torch.cuda.synchronize()
            end_time = time.time()

            inference_time = end_time - start_time
            total_time += inference_time
            total_images += 1

            correct, labeled, inter, unoin, conf_matrix_test = eval_metrics(output, label, config['num_classes'],
                                                                            conf_matrix_test)
            correct_sum += correct
            labeled_sum += labeled
            inter_sum += inter
            unoin_sum += unoin
            pixelAcc = 1.0 * correct_sum / (np.spacing(1) + labeled_sum)
            mIoU = 1.0 * inter_sum / (np.spacing(1) + unoin_sum)

            for i in range(config['num_classes']):
                class_precision[i] = 1.0 * conf_matrix_test[i, i] / conf_matrix_test[:, i].sum()
                class_recall[i] = 1.0 * conf_matrix_test[i, i] / conf_matrix_test[i].sum()
                class_f1[i] = (2.0 * class_precision[i] * class_recall[i]) / (class_precision[i] + class_recall[i])

    avg_fps = total_images / total_time if total_time > 0 else 0
    avg_time_per_image = (total_time / total_images * 1000) if total_images > 0 else 0  # 转换为毫秒

    print(
        'OA {:.5f} |IOU {} |mIoU {:.5f} |class_precision {}| class_recall {} | class_f1 {}| FPS {:.2f} | Avg time per image {:.2f} ms'.format(
            pixelAcc, toString(mIoU), mIoU.mean(), toString(class_precision), toString(class_recall),
            toString(class_f1), avg_fps, avg_time_per_image))

    np.savetxt(os.path.join("confuse_matrix", selected + '_yanxing_matrix_test.txt'), conf_matrix_test, fmt="%d")


if __name__ == "__main__":
    with open(r'eval_config.json', encoding='utf-8') as f:
        config = json.load(f)
    eval(config)
