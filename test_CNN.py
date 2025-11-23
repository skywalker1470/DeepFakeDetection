import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import cv2
from network.models import model_selection
from dataset.transform import xception_default_data_transforms
from dataset.mydataset import MyDataset

def main():
    parse = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parse.add_argument('--batch_size', '-bz', type=int, default=32)
    parse.add_argument('--test_list', '-tl', type=str, default='./data_list/Deepfakes_c0_test.txt')
    parse.add_argument('--model_path', '-mp', type=str, default='./pretrained_models/df_c0_best.pkl')
    parse.add_argument('--use_cuda', action='store_true')
    args = parse.parse_args()

    test_list = args.test_list
    batch_size = args.batch_size
    model_path = args.model_path
    use_cuda = args.use_cuda

    torch.backends.cudnn.benchmark = True

    test_dataset = MyDataset(txt_path=test_list, transform=xception_default_data_transforms['test'])
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=8)
    test_dataset_size = len(test_dataset)

    corrects = 0

    model = model_selection(modelname='xception', num_out_classes=2, dropout=0.5)
    # Load model weights to CPU or CUDA accordingly
    device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load(model_path, map_location=device))
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        for (images, labels) in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs.data, 1)
            corrects += torch.sum(preds == labels.data).float()
            print('Iteration Acc {:.4f}'.format(torch.sum(preds == labels.data).float() / batch_size))
    acc = corrects / test_dataset_size
    print('Test Acc: {:.4f}'.format(acc))

if __name__ == '__main__':
    main()
