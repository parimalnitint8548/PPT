#!/usr/bin/env python
""" Downloads FaceForensics++ and Deep Fake Detection public data release
Example usage:
    python download.py ./ffpp_full -d all -c c23 -t videos --server EU2 -n 100
"""
# -*- coding: utf-8 -*-
import argparse
import os
import urllib.request
import tempfile
import time
import sys
import json
from tqdm import tqdm
from os.path import join

# URLs and filenames
FILELIST_URL = 'misc/filelist.json'
DEEPFEAKES_DETECTION_URL = 'misc/deepfake_detection_filenames.json'
DEEPFAKES_MODEL_NAMES = ['decoder_A.h5', 'decoder_B.h5', 'encoder.h5']

# Parameters
DATASETS = {
    'original_youtube_videos': 'misc/downloaded_youtube_videos.zip',
    'original_youtube_videos_info': 'misc/downloaded_youtube_videos_info.zip',
    'original': 'original_sequences/youtube',
    'DeepFakeDetection_original': 'original_sequences/actors',
    'Deepfakes': 'manipulated_sequences/Deepfakes',
    'DeepFakeDetection': 'manipulated_sequences/DeepFakeDetection',
    'Face2Face': 'manipulated_sequences/Face2Face',
    'FaceShifter': 'manipulated_sequences/FaceShifter',
    'FaceSwap': 'manipulated_sequences/FaceSwap',
    'NeuralTextures': 'manipulated_sequences/NeuralTextures'
}
ALL_DATASETS = list(DATASETS.keys())
COMPRESSION = ['raw', 'c23', 'c40']
TYPE = ['videos', 'masks', 'models']
SERVERS = ['EU', 'EU2', 'CA']


def parse_args():
    parser = argparse.ArgumentParser(
        description='Downloads FaceForensics++ v3 public data release.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('output_path', type=str, help='Output directory.')
    parser.add_argument('-d', '--dataset', type=str, default='all',
                        choices=ALL_DATASETS + ['all'],
                        help='Which dataset to download')
    parser.add_argument('-c', '--compression', type=str, default='c23',
                        choices=COMPRESSION,
                        help='Compression: raw, c23, or c40')
    parser.add_argument('-t', '--type', type=str, default='videos',
                        choices=TYPE,
                        help='File type: videos, masks, or models')
    parser.add_argument('-n', '--num_videos', type=int, default=None,
                        help='Limit number of videos (for testing)')
    parser.add_argument('--server', type=str, default='EU2',
                        choices=SERVERS,
                        help='Server to download from (EU, EU2, CA)')
    args = parser.parse_args()

    # URLs
    if args.server == 'EU':
        server_url = 'http://canis.vc.in.tum.de:8100/'
    elif args.server == 'EU2':
        server_url = 'http://kaldir.vc.in.tum.de/faceforensics/'
    elif args.server == 'CA':
        server_url = 'http://falas.cmpt.sfu.ca:8100/'
    else:
        raise Exception(f'Invalid server: {args.server}')
    args.tos_url = server_url + 'webpage/FaceForensics_TOS.pdf'
    args.base_url = server_url + 'v3/'
    args.deepfakes_model_url = args.base_url + 'manipulated_sequences/Deepfakes/models/'
    return args


def download_files(filenames, base_url, output_path):
    os.makedirs(output_path, exist_ok=True)
    for filename in tqdm(filenames, desc=f"Downloading to {output_path}"):
        download_file(base_url + filename, join(output_path, filename))


def download_file(url, out_file):
    out_dir = os.path.dirname(out_file)
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isfile(out_file):
        fh, out_file_tmp = tempfile.mkstemp(dir=out_dir)
        os.close(fh)
        urllib.request.urlretrieve(url, out_file_tmp)
        os.rename(out_file_tmp, out_file)


def main(args):
    # TOS
    print('By pressing any key you confirm that you agree to the FaceForensics++ terms of use:')
    print(args.tos_url)
    input('Press Enter to continue, or CTRL-C to abort.')

    c_datasets = [args.dataset] if args.dataset != 'all' else ALL_DATASETS
    c_type = args.type
    c_compression = args.compression
    num_videos = args.num_videos
    output_path = args.output_path

    os.makedirs(output_path, exist_ok=True)

    for dataset in c_datasets:
        dataset_path = DATASETS[dataset]
        print(f"\nDownloading {c_type} from dataset '{dataset}'")

        # Load filelist
        if 'original' in dataset_path:
            file_pairs = json.loads(urllib.request.urlopen(args.base_url + FILELIST_URL).read().decode("utf-8"))
            filelist = [f for pair in file_pairs for f in pair]
        else:
            file_pairs = json.loads(urllib.request.urlopen(args.base_url + FILELIST_URL).read().decode("utf-8"))
            filelist = ['_'.join(pair) for pair in file_pairs]
            if c_type != 'models':
                filelist += ['_'.join(pair[::-1]) for pair in file_pairs]

        if num_videos is not None:
            print(f"Limiting to first {num_videos} videos")
            filelist = filelist[:num_videos]

        # Download videos
        if c_type == 'videos':
            dataset_videos_url = args.base_url + f"{dataset_path}/{c_compression}/{c_type}/"
            dataset_output_path = join(output_path, dataset_path, c_compression, c_type)
            filelist = [f + ".mp4" for f in filelist]
            download_files(filelist, dataset_videos_url, dataset_output_path)

        elif c_type == 'masks':
            dataset_mask_url = args.base_url + f"{dataset_path}/masks/{c_type}/"
            dataset_output_path = join(output_path, dataset_path, c_type, 'videos')
            filelist = [f + ".mp4" for f in filelist]
            download_files(filelist, dataset_mask_url, dataset_output_path)

        elif c_type == 'models' and dataset == "Deepfakes":
            dataset_output_path = join(output_path, dataset_path, c_type)
            for folder in tqdm(filelist, desc="Deepfakes models"):
                folder_url = args.deepfakes_model_url + folder + '/'
                download_files(DEEPFAKES_MODEL_NAMES, folder_url, join(dataset_output_path, folder))


if __name__ == "__main__":
    args = parse_args()
    main(args)
    print("\nDownload complete.")   