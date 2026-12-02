
"""Evaluate CanalGuard AI's waste detection model on a labeled split."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import ultralytics
import yaml
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / 'models/trained/waste/best.pt'
DATASET_PATH = ROOT_DIR / 'datasets/processed/waste/data.yaml'
REPORT_DIR = ROOT_DIR / 'reports/waste_evaluation'


def calculate_f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def normalize_names(names):
    if isinstance(names, list):
        return dict(enumerate(names))
    return {int(key): value for key, value in names.items()}


def evaluate_model(args):
    model_path = args.model.resolve()
    data_path = args.data.resolve()
    for path in (model_path, data_path):
        if not path.is_file():
            raise FileNotFoundError(f'Required file not found: {path}')

    with data_path.open(encoding='utf-8') as file:
        config = yaml.safe_load(file)
    if not config.get(args.split):
        raise ValueError(f'Dataset YAML does not define the {args.split!r} split.')

    model = YOLO(str(model_path))
    if model.task != 'detect':
        raise ValueError('Expected an object detection model.')
    names = normalize_names(model.names)
    if names != normalize_names(config['names']):
        raise ValueError('Model and dataset class mappings do not match.')

    device = args.device if args.device is not None else ('0' if torch.cuda.is_available() else 'cpu')
    print(f'Evaluation device: {device}')
    if device == '0' and torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    run_name = f'waste_{args.split}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    metrics = model.val(
        data=str(data_path), split=args.split, imgsz=args.imgsz,
        batch=args.batch, device=device, conf=0.001, iou=0.7,
        plots=True, verbose=True, project=str(REPORT_DIR),
        name=run_name, exist_ok=False,
    )

    box = metrics.box
    evaluated = {int(class_id): index for index, class_id in enumerate(box.ap_class_index)}
    if not evaluated:
        raise ValueError('No evaluated classes. Check the ground-truth annotations.')

    class_results = []
    for class_id, name in sorted(names.items()):
        row = dict(class_id=class_id, class_name=name, evaluated=class_id in evaluated,
                   precision=None, recall=None, f1_score=None, AP50=None, AP50_95=None)
        if class_id in evaluated:
            p, r, ap50, ap = map(float, box.class_result(evaluated[class_id]))
            row.update(precision=p, recall=r, f1_score=calculate_f1(p, r), AP50=ap50, AP50_95=ap)
        class_results.append(row)

    precision, recall = float(box.mp), float(box.mr)
    f1_scores = [row['f1_score'] for row in class_results if row['evaluated']]
    speed = {key: float(metrics.speed[key]) for key in ('preprocess', 'inference', 'postprocess')}
    results = {
        'model': str(model_path), 'dataset': str(data_path), 'dataset_split': args.split,
        'device': device, 'image_size': args.imgsz, 'batch_size': args.batch,
        'ultralytics_version': ultralytics.__version__, 'torch_version': str(torch.__version__),
        'precision': precision, 'recall': recall,
        'mean_class_f1': sum(f1_scores) / len(f1_scores),
        'f1_from_mean_precision_recall': calculate_f1(precision, recall),
        'mAP50': float(box.map50), 'mAP50_95': float(box.map),
        'preprocessing_ms': speed['preprocess'], 'inference_ms': speed['inference'],
        'postprocessing_ms': speed['postprocess'], 'total_latency_ms': sum(speed.values()),
        'model_size_mib': model_path.stat().st_size / 1024**2,
    }
    output = Path(getattr(metrics, 'save_dir', REPORT_DIR / run_name))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'evaluation_metrics.json').open('w', encoding='utf-8') as file:
        json.dump({'overall_metrics': results, 'class_metrics': class_results}, file, indent=4, allow_nan=False)
    pd.DataFrame([results]).to_csv(output / 'evaluation_metrics.csv', index=False)
    pd.DataFrame(class_results).to_csv(output / 'class_metrics.csv', index=False)

    print('\nCANALGUARD AI — WASTE MODEL EVALUATION')
    for key in ('precision', 'recall', 'mean_class_f1', 'mAP50', 'mAP50_95', 'inference_ms', 'total_latency_ms', 'model_size_mib'):
        print(f'{key:28s}: {results[key]:.4f}')
    print('\n' + pd.DataFrame(class_results).to_string(index=False))
    print(f'\nReports saved to: {output}')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL_PATH)
    parser.add_argument('--data', type=Path, default=DATASET_PATH)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', default=None, help='Override automatic device selection, e.g. cpu or 0')
    evaluate_model(parser.parse_args())


if __name__ == '__main__':
    main()
