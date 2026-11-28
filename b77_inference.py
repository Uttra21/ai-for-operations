import json, re
import numpy as np
import torch
import torch.nn as nn

def tokenize(text):
    return re.findall(r"[a-z0-9']+|[?!.,]", str(text).lower())

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, emb_dim=100, hidden=64, layers=2, emb_dropout=0.3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.spatial_dropout = nn.Dropout1d(emb_dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, lengths):
        emb = self.spatial_dropout(self.embedding(x).transpose(1, 2)).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (torch.arange(x.size(1))[None, :] < lengths[:, None]).unsqueeze(-1)
        return self.fc(self.dropout((out * mask).sum(1) / mask.sum(1)))

class IntentRouter:
    def __init__(self, art_dir, threshold, urgent_team='fraud_security', safety_net=0.20):
        ckpt = torch.load(f'{art_dir}/bilstm_final.pt', map_location='cpu')
        with open(f'{art_dir}/vocab.json') as f:
            self.itos = json.load(f)
        with open(f'{art_dir}/teams.json') as f:
            teams = json.load(f)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.labels = ckpt['label_names']
        self.max_len = ckpt['config']['max_len']
        self.intent_team = {i: t for t, intents in teams.items() for i in intents}
        self.threshold, self.urgent_team, self.safety_net = threshold, urgent_team, safety_net
        self.model = BiLSTMClassifier(len(self.itos), len(self.labels))
        self.model.load_state_dict(ckpt['state_dict'])
        self.model.eval()

    @torch.no_grad()
    def predict_text(self, sentence, top_k=3):
        ids = [self.stoi.get(t, 1) for t in tokenize(sentence)][:self.max_len] or [1]
        probs = torch.softmax(self.model(torch.tensor([ids]), torch.tensor([len(ids)])), 1)[0].numpy()
        top = probs.argsort()[::-1][:top_k]
        urgent_p = sum(p for p, n in zip(probs, self.labels) if self.intent_team[n] == self.urgent_team)
        best = self.labels[top[0]]
        if urgent_p >= self.safety_net:
            action = 'URGENT: fast-track to fraud & security'
        elif probs[top[0]] >= self.threshold:
            action = f'Auto-route to {self.intent_team[best]}'
        else:
            action = 'Send to human triage (low confidence)'
        return {'intent': best, 'team': self.intent_team[best], 'confidence': float(probs[top[0]]),
                'top_intents': {self.labels[i]: round(float(probs[i]), 3) for i in top},
                'urgent_probability': round(float(urgent_p), 3), 'action': action}
