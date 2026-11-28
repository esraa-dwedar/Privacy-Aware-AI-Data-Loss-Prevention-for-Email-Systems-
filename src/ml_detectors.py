"""Phase 3 — machine-learning detectors.

TfidfDetector  email-level multi-label classifier: word (1-2) + character (2-5) n-grams,
               one logistic regression per category. C and per-category thresholds are chosen
               by template-grouped cross-validation on the training split (tune_cv).
SpanTagger     fine-tuned transformer (default roberta-base) that labels every token
               O / B-<CAT> / I-<CAT>. Gives categories AND exact spans, so it can drive masking.
               Long emails are handled with overlapping windows.
"""
from __future__ import annotations
import json, math, random
import numpy as np
from detectors import Detection, CATEGORIES, email_text, partial_level

# ===================================================================== TF-IDF + LR
class TfidfDetector:
    name = "tfidf_lr"

    def __init__(self, C=4.0, thresholds=None, seed=42):
        self.C, self.seed = C, seed
        self.thresholds = thresholds or {c: 0.5 for c in CATEGORIES}
        self.last_low_confidence = False

    def _build(self, C):
        from sklearn.pipeline import make_pipeline, make_union
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.multiclass import OneVsRestClassifier
        feats = make_union(
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False))
        clf = OneVsRestClassifier(LogisticRegression(C=C, class_weight="balanced", max_iter=4000,
                                                     random_state=self.seed))
        return make_pipeline(feats, clf)

    def fit(self, texts, Y):
        self.model = self._build(self.C).fit(texts, Y)
        return self

    def tune(self, train_texts, Y_train, val_texts, Y_val, Cs=(0.5, 1, 2, 4, 8, 16)):
        """Pick C, then one threshold per category, by validation F1. Test data is never used."""
        from sklearn.metrics import f1_score
        best = None
        for C in Cs:
            m = self._build(C).fit(train_texts, Y_train)
            f1 = f1_score(Y_val, (m.predict_proba(val_texts) >= 0.5).astype(int), average="macro", zero_division=0)
            if best is None or f1 > best[0]:
                best = (f1, C, m)
        _, self.C, self.model = best
        P = self.model.predict_proba(val_texts)
        for j, c in enumerate(CATEGORIES):
            grid = np.arange(0.10, 0.91, 0.05)
            scores = np.array([f1_score(Y_val[:, j], (P[:, j] >= t).astype(int), zero_division=0) for t in grid])
            ties = grid[scores >= scores.max() - 1e-9]
            self.thresholds[c] = float(ties[np.argmin(np.abs(ties - 0.5))])   # among equal F1, stay near 0.5
        return self

    def tune_cv(self, texts, Y, groups, Cs=(0.5, 1, 2, 4, 8, 16), folds=5):
        """Robust tuning: template-grouped K-fold over the given data (a template never appears in
        both the fitting and the scoring part of a fold). C and per-category thresholds are chosen on
        out-of-fold probabilities, then the final model is fit on all of the given data.
        Out-of-fold probabilities are kept in self.oof_ so they can be reported."""
        from sklearn.model_selection import GroupKFold
        from sklearn.metrics import f1_score
        texts = np.asarray(texts, dtype=object); groups = np.asarray(groups)
        best = None
        for C in Cs:
            oof = np.zeros(Y.shape, dtype=float)
            for tr, te in GroupKFold(n_splits=folds).split(texts, Y, groups):
                oof[te] = self._build(C).fit(list(texts[tr]), Y[tr]).predict_proba(list(texts[te]))
            f1 = f1_score(Y, (oof >= 0.5).astype(int), average="macro", zero_division=0)
            if best is None or f1 > best[0]:
                best = (f1, C, oof)
        _, self.C, oof = best
        grid = np.arange(0.10, 0.91, 0.05)
        for j, c in enumerate(CATEGORIES):
            scores = np.array([f1_score(Y[:, j], (oof[:, j] >= t).astype(int), zero_division=0) for t in grid])
            ties = grid[scores >= scores.max() - 1e-9]
            self.thresholds[c] = float(ties[np.argmin(np.abs(ties - 0.5))])
        self.model = self._build(self.C).fit(list(texts), Y)
        self.oof_ = oof
        return self

    def proba(self, texts):
        return self.model.predict_proba(texts)

    def detect(self, text):
        p = self.model.predict_proba([text])[0]
        out, low = [], False
        for j, c in enumerate(CATEGORIES):
            t = self.thresholds[c]
            if p[j] >= t:
                out.append(Detection(0, 0, c, float(p[j]), self.name, "email-level"))
            elif p[j] >= max(t - 0.10, 0.30):   # just under the threshold: uncertain, never Allow silently
                low = True
        self.last_low_confidence = low
        return out

    def save(self, path):
        import joblib
        joblib.dump({"model": self.model, "C": self.C, "thresholds": self.thresholds}, path)

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path)
        obj = cls(C=d["C"], thresholds=d["thresholds"]); obj.model = d["model"]
        return obj


# ===================================================================== span tagger
def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


LABELS = ["O"] + [f"{p}-{c}" for c in CATEGORIES for p in ("B", "I")]
L2I = {l: i for i, l in enumerate(LABELS)}


def align_labels(offsets, spans):
    """Token labels from character spans. offsets: [(s, e)] per token ((0,0) = special token).
    spans: [(start, end, category)] in the same text. Returns label ids (-100 for special tokens)."""
    labels, prev_span = [], None
    for s, e in offsets:
        if s == e:
            labels.append(-100); prev_span = None; continue
        hit = next((sp for sp in spans if sp[0] <= s < sp[1]), None)
        if hit is None:
            labels.append(L2I["O"]); prev_span = None
        else:
            tag = "I" if prev_span == hit else "B"
            labels.append(L2I[f"{tag}-{hit[2]}"]); prev_span = hit
    return labels


def decode_tokens(tokens):
    """tokens: [(start, end, label, prob)] sorted by start, deduplicated.
    Returns [(start, end, category, mean_prob)] — a new span starts at B- or on a category change."""
    spans, cur = [], None
    for s, e, lab, p in tokens:
        if lab == "O":
            if cur: spans.append(cur); cur = None
            continue
        tag, cat = lab.split("-", 1)
        if cur and cat == cur[2] and (tag == "I" or s <= cur[1] + 1):
            cur = (cur[0], e, cat, cur[3] + [p])
        else:
            if cur: spans.append(cur)
            cur = (s, e, cat, [p])
    if cur: spans.append(cur)
    return [(s, e, c, float(np.mean(ps))) for s, e, c, ps in spans]


def gold_spans(row):
    """Gold spans of a dataset row, shifted into email_text(subject, body) coordinates."""
    shift = len(row["subject"] if isinstance(row["subject"], str) else "") + 1
    out = []
    for sp in json.loads(row["spans"]):
        off = shift if sp["field"] == "body" else 0
        out.append((sp["start"] + off, sp["end"] + off, sp["category"]))
    return out


class SpanTagger:
    name = "span_tagger"

    def __init__(self, model_name="roberta-base", max_len=256, stride=64, device=None, seed=42):
        import torch
        from transformers import AutoTokenizer, AutoModelForTokenClassification
        self.torch = torch
        self.model_name, self.max_len, self.stride, self.seed = model_name, max_len, stride, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(seed)   # before the model is built, so the new classification head is reproducible
        self.tok = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True) \
            if "roberta" in model_name else AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I).to(self.device)
        self.min_score = 0.5
        self.last_low_confidence = False

    # ---------------- encoding
    def _windows(self, text):
        return self.tok(text, truncation=True, max_length=self.max_len, stride=self.stride,
                        return_overflowing_tokens=True, return_offsets_mapping=True)

    def _encode_rows(self, rows):
        feats = []
        for row in rows:
            text = email_text(row["subject"], row["body"])
            enc = self._windows(text)
            spans = gold_spans(row)
            for ids, offs in zip(enc["input_ids"], enc["offset_mapping"]):
                feats.append((ids, align_labels(offs, spans)))
        return feats

    def _batches(self, feats, bs, shuffle, rng):
        idx = list(range(len(feats)))
        if shuffle: rng.shuffle(idx)
        pad = self.tok.pad_token_id
        for i in range(0, len(idx), bs):
            chunk = [feats[j] for j in idx[i:i + bs]]
            L = max(len(f[0]) for f in chunk)
            ids = [f[0] + [pad] * (L - len(f[0])) for f in chunk]
            lab = [f[1] + [-100] * (L - len(f[1])) for f in chunk]
            att = [[1] * len(f[0]) + [0] * (L - len(f[0])) for f in chunk]
            T = self.torch.tensor
            yield T(ids).to(self.device), T(att).to(self.device), T(lab).to(self.device)

    # ---------------- training
    def fit(self, train_rows, val_rows, epochs=8, lr=3e-5, bs=16, warmup=0.1, weight_decay=0.01,
            patience=3, log=print, micro_bs=None, grad_checkpointing=None):
        """Fine-tune with AdamW + linear warm-up/decay and mixed precision on GPU.
        The checkpoint with the best validation span-F1 is kept (early stopping).

        Memory: each optimizer step still uses `bs` examples, but they are processed in
        micro-batches of `micro_bs` with gradient accumulation (default: bs on GPU, 2 on CPU).
        Gradient checkpointing (default: on for CPU) trades compute for a much smaller
        activation footprint. Both keep the training recipe (effective batch, lr schedule) unchanged."""
        torch = self.torch
        from transformers import get_linear_schedule_with_warmup
        on_gpu = self.device == "cuda"
        small_gpu = on_gpu and torch.cuda.get_device_properties(0).total_memory < 10 * 2**30   # e.g. GTX 1650 4 GB
        if micro_bs is None: micro_bs = 2 if not on_gpu else (4 if small_gpu else bs)
        micro_bs = min(micro_bs, bs)
        accum = math.ceil(bs / micro_bs)
        if grad_checkpointing is None: grad_checkpointing = (not on_gpu) or small_gpu
        if grad_checkpointing: self.model.gradient_checkpointing_enable()
        set_seed(self.seed)
        rng = random.Random(self.seed)
        train = self._encode_rows(train_rows)
        steps = epochs * math.ceil(len(train) / bs)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
        use_amp = on_gpu
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        log(f"training on {self.device}: {len(train)} windows, batch {bs} = {accum} x {micro_bs}"
            f"{' + gradient checkpointing' if grad_checkpointing else ''}")
        best, best_state, bad, history = -1, None, 0, []
        for ep in range(1, epochs + 1):
            self.model.train(); total, nb = 0.0, 0
            for ids, att, lab in self._batches(train, bs, True, rng):   # one optimizer step per batch
                nb += 1
                opt.zero_grad(set_to_none=True)
                n_parts = math.ceil(len(ids) / micro_bs); batch_loss = 0.0
                for k in range(0, len(ids), micro_bs):
                    sl = slice(k, k + micro_bs)
                    L = int(att[sl].sum(1).max())          # trim padding of this micro-batch
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        loss = self.model(input_ids=ids[sl, :L].contiguous(),
                                          attention_mask=att[sl, :L].contiguous(),
                                          labels=lab[sl, :L].contiguous()).loss / n_parts
                    scaler.scale(loss).backward()
                    batch_loss += loss.item(); del loss
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                total += batch_loss
            total /= max(nb, 1)   # mean loss per batch
            m = self.evaluate(val_rows)
            history.append(dict(epoch=ep, train_loss=total, **m))
            log(f"epoch {ep}: loss {total:.3f} | val span-F1 {m['span_f1']:.3f} "
                f"(P {m['span_p']:.3f} R {m['span_r']:.3f}) | val email macro-F1 {m['email_macro_f1']:.3f}")
            if m["span_f1"] > best:
                best, bad = m["span_f1"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    log("early stop"); break
        del opt, sched, train
        if grad_checkpointing: self.model.gradient_checkpointing_disable()
        self.model.load_state_dict(best_state); del best_state
        import gc; gc.collect()
        return history

    # ---------------- inference
    def predict_spans(self, text):
        torch = self.torch
        self.model.eval()
        enc = self._windows(text)
        best = {}   # token char range -> (label, prob); overlapping windows keep the most confident
        with torch.no_grad():
            for ids, offs in zip(enc["input_ids"], enc["offset_mapping"]):
                logits = self.model(input_ids=torch.tensor([ids]).to(self.device)).logits[0]
                probs = torch.softmax(logits.float(), -1).cpu().numpy()
                for (s, e), p in zip(offs, probs):
                    if s == e: continue
                    k = int(p.argmax()); conf = float(p[k])
                    if (s, e) not in best or conf > best[(s, e)][1]:
                        best[(s, e)] = (LABELS[k], conf)
        tokens = sorted((s, e, lab, conf) for (s, e), (lab, conf) in best.items())
        return decode_tokens(tokens)

    def detect(self, text):
        spans = self.predict_spans(text)
        self.last_low_confidence = any(sc < self.min_score + 0.15 for *_, sc in spans if sc >= self.min_score)
        return [Detection(s, e, c, sc, self.name, "token-BIO", partial_level(text[s:e], c))
                for s, e, c, sc in spans if sc >= self.min_score]

    def evaluate(self, rows):
        """Span-level (character-overlap, same category) P/R/F1 and email-level macro-F1."""
        tp = fp = fn = 0
        email_tp = {c: 0 for c in CATEGORIES}; email_fp = dict(email_tp); email_fn = dict(email_tp)
        for row in rows:
            text = email_text(row["subject"], row["body"])
            pred = [(s, e, c) for s, e, c, sc in self.predict_spans(text) if sc >= self.min_score]
            gold = gold_spans(row)
            matched = set()
            for p in pred:
                hit = next((i for i, g in enumerate(gold) if g[2] == p[2] and p[0] < g[1] and g[0] < p[1]), None)
                if hit is None: fp += 1
                else: tp += 1; matched.add(hit)
            fn += len(gold) - len(matched)
            pc, gc = {p[2] for p in pred}, {g[2] for g in gold}
            for c in CATEGORIES:
                email_tp[c] += (c in pc and c in gc); email_fp[c] += (c in pc and c not in gc); email_fn[c] += (c not in pc and c in gc)
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        f1s = []
        for c in CATEGORIES:
            p = email_tp[c] / max(email_tp[c] + email_fp[c], 1); r = email_tp[c] / max(email_tp[c] + email_fn[c], 1)
            f1s.append(0 if p + r == 0 else 2 * p * r / (p + r))
        return dict(span_p=P, span_r=R, span_f1=0 if P + R == 0 else 2 * P * R / (P + R),
                    email_macro_f1=float(np.mean(f1s)))

    def save(self, path):
        self.model.save_pretrained(path); self.tok.save_pretrained(path)
        json.dump({"min_score": self.min_score, "max_len": self.max_len, "stride": self.stride, "seed": self.seed},
                  open(f"{path}/dlp_config.json", "w"))

    @classmethod
    def load(cls, path):
        cfg = json.load(open(f"{path}/dlp_config.json"))
        obj = cls(model_name=path, max_len=cfg["max_len"], stride=cfg["stride"], seed=cfg.get("seed", 42))
        obj.min_score = cfg["min_score"]
        return obj
