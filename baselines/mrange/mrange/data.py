import csv
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(self, path, num_classes=2):
        path = Path(path)
        with path.open(encoding='utf-8', newline='') as f:
            if path.suffix.lower() == '.jsonl':
                records = [json.loads(line) for line in f if line.strip()]
            elif path.suffix.lower() == '.csv':
                records = list(csv.DictReader(f))
            else:
                raise ValueError('Dataset must be .jsonl or .csv')
        if not records:
            raise ValueError(f'Empty dataset: {path}')
        self.items = []
        for i, row in enumerate(records, 1):
            text = row.get('text')
            label = str(row.get('label', ''))
            if not isinstance(text, str) or not text.strip() or not label.isdigit() or int(label) >= num_classes:
                raise ValueError(f'{path}:{i}: expected non-empty text and label in [0, {num_classes})')
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big') % (2**63 - 1)
            self.items.append((text, int(label), seed))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class Collator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer, self.max_length = tokenizer, max_length

    def __call__(self, items):
        texts, labels, seeds = zip(*items)
        encoded = self.tokenizer(list(texts), truncation=True, max_length=self.max_length, padding=True, return_tensors='pt')
        return {'input_ids': encoded['input_ids'], 'attention_mask': encoded['attention_mask'], 'labels': torch.tensor(labels), 'seeds': seeds}
