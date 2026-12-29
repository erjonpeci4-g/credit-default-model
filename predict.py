"""
predict.py  —  Inference script for Credit Card Default Prediction
CCS6611 Deep Learning  |  Group Challenge 1

Usage:
    python predict.py --input test_data.csv --output predictions.csv

Input  : CSV/XLS/XLSX in the same schema as training data. The target column is ignored.
Output : CSV with columns [ID, prediction]  (0=no default, 1=default). If the input file
         contains an ID column, it is preserved in the output.
"""

import argparse
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# Model definition (must exactly match training architecture)
class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features, dropout_rate=0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_features, out_features), nn.BatchNorm1d(out_features),
            nn.GELU(), nn.Dropout(dropout_rate),
            nn.Linear(out_features, out_features), nn.BatchNorm1d(out_features),
        )
        self.skip = (nn.Linear(in_features, out_features, bias=False)
                     if in_features != out_features else nn.Identity())
        self.activation = nn.GELU()
        self.dropout    = nn.Dropout(dropout_rate)

    def forward(self, x):
        return self.dropout(self.activation(self.block(x) + self.skip(x)))


class CreditDefaultNet(nn.Module):
    def __init__(self, input_dim, dropout_rate=0.3, stem_width=82):
        super().__init__()
        h = stem_width
        self.stem = nn.Sequential(
            nn.Linear(input_dim, h), nn.BatchNorm1d(h),
            nn.GELU(), nn.Dropout(dropout_rate),
        )
        self.res1 = ResidualBlock(h, h, dropout_rate)
        self.res2 = ResidualBlock(h, h // 2, dropout_rate)
        self.res3 = ResidualBlock(h // 2, h // 4, dropout_rate)
        self.head = nn.Sequential(
            nn.Linear(h // 4, 32), nn.BatchNorm1d(32), nn.GELU(),
            nn.Dropout(dropout_rate * 0.5), nn.Linear(32, 2),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        return self.head(x)


def load_input(path):
    """UCI .xls/.xlsx: two-row header → use header=1 (same as training notebook)."""
    pl = str(path).lower()
    if pl.endswith(('.xls', '.xlsx')):
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def preprocess(data, meta):
    """Apply identical preprocessing pipeline used during training."""
    for col in ['ID', 'default payment next month', 'target']:
        if col in data.columns:
            data = data.drop(columns=[col])

    data['EDUCATION'] = data['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
    data['MARRIAGE']  = data['MARRIAGE'].replace({0: 3})

    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    data['util_rate'] = data['BILL_AMT1'] / (data['LIMIT_BAL'] + 1e-9)
    data['delay_x_util'] = data['PAY_0'] * data['util_rate']
    data['pay_coverage'] = data['PAY_AMT1'] / (data['BILL_AMT1'].abs() + 1e-9)
    data['debt_growth'] = (data['BILL_AMT1'] - data['BILL_AMT2']) / (data['LIMIT_BAL'] + 1e-9)
    for i in range(1, 4):
        data[f'pay_ratio_{i}'] = data[f'PAY_AMT{i}'] / (data[f'BILL_AMT{i}'].abs() + 1e-9)
    data['total_delay']   = data[pay_cols].clip(lower=0).sum(axis=1)
    data['bill_trend']    = data['BILL_AMT1'] - data['BILL_AMT6']
    data['max_pay_delay'] = data[pay_cols].max(axis=1)

    data = pd.get_dummies(data, columns=meta['cat_features'], drop_first=False)

    for col in meta['feature_names']:  # add any missing one-hot columns as 0
        if col not in data.columns:
            data[col] = 0
    data = data[meta['feature_names']]  # enforce column order

    return meta['scaler'].transform(data.values.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description='Credit Card Default Inference')
    parser.add_argument('--input',  required=True,             help='Input CSV path')
    parser.add_argument('--output', required=True,             help='Output CSV path')
    parser.add_argument('--model',  default='best_model.pth',  help='Model checkpoint')
    parser.add_argument('--meta',   default='inference_meta.pkl', help='Metadata pickle')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(args.meta, 'rb') as f:
        meta = pickle.load(f)

    stem_w = int(meta.get('stem_width', 82))
    model = CreditDefaultNet(
        meta['input_dim'], meta['dropout_rate'], stem_width=stem_w).to(device)
    ckpt  = torch.load(args.model, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    data = load_input(args.input)
    output_ids = data['ID'].copy() if 'ID' in data.columns else pd.Series(range(len(data)))
    X    = preprocess(data.copy(), meta)
    X_t  = torch.tensor(X, dtype=torch.float32).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(X_t), dim=1)[:, 1].cpu().numpy()

    predictions = (probs >= meta['threshold']).astype(int)

    pd.DataFrame({'ID': output_ids, 'prediction': predictions}) \
      .to_csv(args.output, index=False)

    print(f'Predictions saved to {args.output}')
    print(f'Predicted defaults: {predictions.sum()} / {len(predictions)} '
          f'({predictions.mean() * 100:.1f}%)')


if __name__ == '__main__':
    main()