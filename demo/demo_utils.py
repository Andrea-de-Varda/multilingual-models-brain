"""
Functions used by the replication demo (encoding_demo.ipynb and run_demo.py).

The functions are copied from the analysis scripts of the paper, so that the demo runs exactly the same
procedure on one model at a time (DistilmBERT, mT5-small or mGPT):
  - extract_embeddings: from get_model_embeddings.py (embeddings_chunked, get_embeddings_tokens, tok_maker, tok_maker_alternat)
  - preproc_align / embed_words / imputate_na: from fit_encoding.py
  - within_encoding / across_encoding / circshift: from fit_encoding.py (monolingual_encoding,
    multilingual_encoding_multitrain, monolingual_encoding_circshift, multilingual_encoding_multitrain_circshift)
  - r_to_z / stouffer: from plot_encoding_mono.py and plot_encoding_multi.py
Only file handling (paths, caching, progress messages) has been simplified.
"""
import os
import pickle
import re

import numpy as np
import numpy.ma as ma
import pandas as pd
from scipy.stats import norm, pearsonr
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHAS = (0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000)
SHIFTS = (26, 52, 78, 104)  # circular shifts (in TRs) used for the significance baselines

LANGS = {"af": "Afrikaans", "nl": "Dutch", "fa": "Farsi", "fr": "French", "lt": "Lithuanian", "mr": "Marathi",
         "no": "Norwegian", "ro": "Romanian", "es": "Spanish", "ta": "Tamil", "tr": "Turkish", "vi": "Vietnamese"}

#----------------------------------------------------------------------------------------------------------
# (ADDED) Settings of each model, copied from get_model_embeddings.py so that the embeddings match the ones 
# in the paper
# hf_name: the model's name on Hugging Face
# sep: character/marker the tokenizer adds to word pieces, that are removed before matching the pieces back 
#      to their word(for DistilmBERT, mT5-small and mGPT, these are "##", "▁" and "Ġ")
# emb_start, emb_end: model returns one row per token, including the special tokens. emb_start and emb_end
#                     are interval margins used to cut off special tokens, such as [CLS] and [SEP]
# context: - "window" refers to the sliding window of the 100 preceding words used in bidirectional models
#            (DistilmBERT), where each word's vector is taken when it is the last word of its window;
#          - "full" takes the whole passage at once (used in causal models, like mGPT)
#          - "chunked_langs" is the exceptions list. For example mGPT uses embeddings() for every language
#             except Tamil, which uses embeddings_chunked(). It is possible that the Tamil passage produces
#             too many tokens for mGPT to read in one run. The file has a similar comment for mBERT's Tamil
#             passage ("did not fit in context, more tokens-per-word in tamil")
# alternative_tok: there are two matching functions in the file to tokenize each word. The default one is 
#                  tok_maker, which tokenizes the whole text and then takes pieces one by one until 
#                  they spell the current word. The other is tok_maker_alternat, for tokenizers whose pieces
#                  don't spell the word when glued together. Here, the alternative_tok = True arg is used only 
#                  for mGPT. We copied the tok_maker_alternat here for mGPT, whose byte level tokenizer can split 
#                  accented or non-Latin characters into byte pieces that don't add up into the original text. 
#                  Furthermore, in the get_model_embeddings.py file, there's a comment that note there may be <unk> 
#                  tokens but "it's inevitable for some tokenizers in some languages"
# split_words: pass the passage to the tokenizer as a list of words instead of a string, so its tokens are the
#              same as the ones alternative_tok matches (only for mGPT in our case)
# replace: characters the tokenizer does not handle, swapped for a simple equivalent before 
#          tokenizing
# n_layers: number of transformer layers, the model returns n_layers + 1 arrays (0 = input layer)
# langs: Study I languages the model covers
#----------------------------------------------------------------------------------------------------------

MODELS = {
  # encoder-only (bidirectional)
  "distilmbert": dict(hf_name="distilbert-base-multilingual-cased",
                     tokenizer_class="DistilBertTokenizer", model_class="DistilBertModel",
                     sep="##", emb_start=1, emb_end=-1, context="window", n_layers=6, # drop [CLS] and [SEP] (first and last)
                     langs=list(LANGS), # all 12 languages
                     replace={"fr": [("…", "...")], "lt": [("–", "-")], "ro": [("–", "-")]}),
  # encoder-decoder: only the encoder is used
  "mt5_small": dict(hf_name="google/mt5-small",
                    tokenizer_class="T5Tokenizer", model_class="MT5EncoderModel",
                    sep="▁", emb_start=0, emb_end=-1, context="window", n_layers=8, langs=list(LANGS), # all 12 languages
                    replace={"fr": [("…", "...")]}),
  # decoder-only (causal)
  "mgpt": dict(hf_name="ai-forever/mGPT",
               tokenizer_class="AutoTokenizer", tokenizer_kwargs={"add_prefix_space": True}, 
               model_class="AutoModel", sep="Ġ", emb_start=0, emb_end=None, context="full", # no special tokens, keep every row
               chunked_langs=("ta",), alternative_tok=True, split_words=True, n_layers=24, # takes the whole passage for all, except Tamil
               langs=["af","fa", "fr", "lt", "mr", "ro", "es", "ta", "tr", "vi"], # no Dutch and Norwegian
               replace={"fr":[("…", "...")]}),
}

# ---------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------
def load_fmri():
    """Per-participant fROI time series of Study I (130 TRs, already shifted by 3 TRs = 6 s).
    Structure: d[language][participant_id][fROI] -> array of 130 values; fROI 'all' = network average."""
    with open(os.path.join(REPO_ROOT, "data", "dict_fROI"), "rb") as f:
        return pickle.load(f)


def load_transcription(lang):
    df = pd.read_csv(os.path.join(REPO_ROOT, "transcribed", f"{lang}.csv"))
    return df[df["end"] <= 260]  # words after 260 s were not scanned


# ---------------------------------------------------------------------------------------------------------
# Embeddings (get_model_embeddings.py)
# ---------------------------------------------------------------------------------------------------------
def tok_maker(a, sep, toker, cased=True):
    # matches each word with its sub-word tokens (credit: https://stackoverflow.com/questions/74458282)
    plainseq = " ".join(a)
    b = [re.sub(sep, "", item) for item in toker.tokenize(plainseq)]
    c = []
    for element in a:
        temp_list = []
        while "".join(temp_list) != (element if cased else element.lower()):
            temp_list.append(b.pop(0))
        c.append(temp_list)
    return c

def tok_maker_alternat(a, sep, toker, cased=True):
  # (ADDED) copied from get_model_embeddings.py, line 63 ("cased" is unused, kept as in the original)
  # Matches words with their sub-word tokens by tokenizing each word on its own. Used for mGPT, whose
  # byte-level pieces don't always spell the original word when glued together
  out = []
  for w in a:
      tok = toker.tokenize(w)
      tok[0] = re.sub(sep, "", tok[0]) # removes the word start marker from the first piece
      out.append(tok)
  return out

def get_embeddings_tokens(tokens, sep, tokenizer, model, emb_start=1, emb_end=-1, alternative_tok=False, split_words=False):
    '''Hidden states of every layer for a list of words, one row per word (sub-word pieces averaged).'''
    # (CHANGED) now also handles mGPT (alternative_tok, split_words)
                            
    import torch
    if split_words: # (ADDED) mGPT: give the tokenizer a list of words
        input_ids = tokenizer.encode(tokens, is_split_into_words=True, return_tensors="pt")
    else: # give the tokenizer one string (the other models)
        input_ids = tokenizer.encode(" ".join(tokens), return_tensors="pt")
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    layer_embs = [h[0].cpu().numpy()[emb_start:emb_end] for h in outputs.hidden_states]  # drop special tokens (according to emb_start, emb_end margins)

    # (ADDED) choose how to match pieces to words
    toks = tok_maker_alternat(tokens, sep, tokenizer) if alternative_tok else tok_maker(tokens, sep, tokenizer)
    if layer_embs[0].shape[0] != sum(len(t) for t in toks):
        raise ValueError("number of embeddings and number of sub-word tokens differ")
    out = {}
    for layer, embs in enumerate(layer_embs):
        words, i = [], 0
        for word in toks:  # average the sub-word tokens of each word
            words.append(embs[i] if len(word) == 1 else np.mean(embs[i:i + len(word)], axis=0))
            i += len(word)
        out[layer] = np.vstack(words) # one row per word
    return out


def extract_embeddings(lang, tokenizer, model, model_key="distilmbert", ctx_size=100, progress=None):
    """Word embeddings for one language. Bidirectional models only see the preceding context: a window of
    (at most) 100 words is slid over the text and only the embedding of the last word of each window is kept.
    Causal models read the whole passage at once."""
    # (CHANGED) reads the model's settings from MODELS instead of fixed DistilmBERT values,
    # so the same function works for DistilmBERT, mT5-small and mGPT 
    
    cfg = MODELS[model_key] # settings of this model from the MODELS dict
    text = load_transcription(lang)["text"].str.cat(sep=" ")

    # (CHANGED) each model has its own replacements (before there were only DistilmBERT char replacing cases)
    for old, new in cfg["replace"].get(lang, []):
        text = text.replace(old, new)
    words = text.split()

    # (ADDED) the model specific arguments for get_embeddings_tokens, collected once and passed with ** options
    options = dict(emb_start=cfg["emb_start"], emb_end=cfg["emb_end"], # emb_start and emb_end can differ between models
                   alternative_tok=cfg.get("alternative_tok", False), # False if the model doesn't set it (only mGPT sets it to True)
                   split_words=cfg.get("split_words", False)) # False if the model doesn't set it (only mGPT sets it)

    # (ADDED) causal models read the whole passage at once; each word only sees the words before it, so no window is needed.
    # Languages in chunked_langs (mGPT: Tamil) use the window below instead.
    if cfg["context"] == "full" and lang not in cfg.get("chunked_langs", ()):
        return get_embeddings_tokens(words, cfg["sep"], tokenizer, model, **options)

    # otherwise, windows of the 100 preceding words, keeping the last word of each
    # first the window grows to cover all words in the context ([w1], [w1, w2]...)
    # then after passing 100 words, it slides by one word
    chunks = [words[0:i] for i in range(1, ctx_size)] + \
             [words[i:i + ctx_size] for i in range(0, len(words) - ctx_size + 1)]
    if progress is None:
        import sys
        progress = sys.stderr.isatty()
    if progress:
        from tqdm.auto import tqdm
        chunks_iter = tqdm(chunks, desc=f"embeddings {lang}", leave=False)
    else:
        chunks_iter = chunks
    final = None
    for chunk in chunks_iter:
        # (CHANGED) uses this model's marker (sep) and options instead of DistilmBERT's ones
        embs = get_embeddings_tokens(chunk, cfg["sep"], tokenizer, model, **options)
        if final is None:
            final = {k: [] for k in embs}
        for layer in embs:
            # (CHANGED) memory fix: .copy() stores only the last word's embedding, so each window's array can be freed,
            # otherwise mGPT would run out of RAM on Tamil in free Google Colab
            final[layer].append(embs[layer][-1].copy())
    return {k: np.array(v) for k, v in final.items()}

def load_model(model_key):
  # (ADDED) Load the tokenizer and model of one entry of MODELS from Hugging Face.
  import transformers
  cfg = MODELS[model_key]

  # look up the classes by their name in MODELS
  tokenizer_class = getattr(transformers, cfg["tokenizer_class"])
  model_class = getattr(transformers, cfg["model_class"])

  # extra tokenizer options if the model has any (mGPT has add_prefix_space=True)
  tokenizer_options = cfg.get("tokenizer_kwargs", {})

  # download the pretrained tokenizer and model
  tokenizer = tokenizer_class.from_pretrained(cfg["hf_name"], **tokenizer_options)
  model = model_class.from_pretrained(cfg["hf_name"])

  model.eval() # evaluation mode (turns off dropout, so embeddings are the same for every run)
  return tokenizer, model

def get_all_embeddings(cache_dir, model="distilmbert", langs=None):
    """Extract (or load from cache_dir) one model's embeddings for the Study I languages it covers."""
    # (CHANGED) 'model' picks the model from MODELS, the default keeps the original distilmBERT behaviour 
    
    cfg = MODELS[model] # settings of the chosen model
    langs = [l for l in (langs or cfg["langs"]) if l in cfg["langs"]] # use the languages mentioned in langs (or all the model covers),
                                                                      # skipping those it doesn't cover  
    os.makedirs(cache_dir, exist_ok=True)
    out, tokenizer, hf_model = {}, None, None # hf_model -> model loaded from Hugging face
    for lang in langs:
        # (CHANGED) one cache file per model and language, so models don't overwrite each other
        # DistilmBERT keeps its old names (cache/distilmbert_ro), so its cache is reused
        path = os.path.join(cache_dir, f"{model}_{lang}")
        if os.path.isfile(path):
            with open(path, "rb") as f:
                out[lang] = pickle.load(f)
            continue
        if hf_model is None: # load the chosen model
            tokenizer, hf_model = load_model(model)

        # (CHANGED) model_key tells extract_embeddings which model's settings to use
        out[lang] = extract_embeddings(lang, tokenizer, hf_model, model_key=model)
      
        with open(path, "wb") as f:
            pickle.dump(out[lang], f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  {LANGS[lang]:<11s} {out[lang][0].shape[0]} words")
    return out


# ---------------------------------------------------------------------------------------------------------
# Alignment of word embeddings with TRs (fit_encoding.py)
# ---------------------------------------------------------------------------------------------------------
def imputate_na(array):
    return np.where(np.isnan(array), ma.array(array, mask=np.isnan(array)).mean(axis=0), array)


def embed_words(embeddings, words_id):
    ids = words_id.astype(int)
    time = np.arange(0, 260, 2)  # 130 TRs of 2 s
    emb_words = np.array([np.mean(embeddings[ids == i], axis=0) for i in range(time.shape[0])])
    return imputate_na(emb_words)  # TRs without words get the mean embedding


def preproc_align(lang, embeddings):
    """TR-level embeddings: average of the words whose offset falls within each 2-s TR."""
    df = load_transcription(lang).reset_index(drop=True)
    time = np.arange(0, 260, 2)
    words_id = np.array([np.where(t > time)[0][-1] for t in df["end"]], dtype=float)
    return embed_words(embeddings, words_id)


# ---------------------------------------------------------------------------------------------------------
# Encoding models (fit_encoding.py)
# ---------------------------------------------------------------------------------------------------------
# (CHANGED) keeps the backend chosen with set_backend() when the notebook reloads this module (importlib.reload),
# otherwise BACKEND is reset to "numpy" and _fit_predict falls back to its much slower numpy branch
BACKEND = globals().get("BACKEND", "numpy")


def set_backend(name=None):
    """Choose the himalaya backend: 'torch_cuda' (GPU, as used for the paper), 'torch' (CPU, ~2x faster
    than numpy) or 'numpy'. With no argument, the fastest available one is used."""
    global BACKEND
    from himalaya.backend import set_backend as _set
    if name is None:
        try:
            import torch
            name = "torch_cuda" if torch.cuda.is_available() else "torch"
        except ImportError:
            name = "numpy"
    _set(name)
    BACKEND = name
    return name


def _fit_predict(Xtr, ytr, Xte):
    """Ridge regression with alpha chosen by nested 5-fold CV on the training folds (himalaya). As in
    fit_encoding.py, the kernel (dual) solver is used when there are fewer samples than features and the
    primal solver otherwise (same solution), and data are passed to torch backends as float32."""
    if Xtr.shape[0] > Xtr.shape[1]:
        from himalaya.ridge import RidgeCV as Est
    else:
        from himalaya.kernel_ridge import KernelRidgeCV as Est
    if BACKEND.startswith("torch"):
        import torch
        dev = "cuda" if BACKEND == "torch_cuda" else "cpu"
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)
        pred = Est(alphas=ALPHAS).fit(t(Xtr), t(ytr[:, None])).predict(t(Xte))
        return pred.detach().cpu().numpy().ravel()
    return np.asarray(Est(alphas=ALPHAS).fit(Xtr, ytr[:, None]).predict(Xte)).ravel()


def cross_participant_cv(X, y_train_participant, y_test_participant, n_splits=10):
    """WITHIN: 10-fold sequential CV, train on one participant, test on the other; returns Pearson r of the
    concatenated held-out predictions and the predictions themselves."""
    preds, ys = [], []
    for tr, te in KFold(n_splits=n_splits, shuffle=False).split(X):
        xs, ysc = StandardScaler(), StandardScaler()
        Xtr, Xte = xs.fit_transform(X[tr]), xs.transform(X[te])
        ytr = ysc.fit_transform(y_train_participant[tr].reshape(-1, 1)).ravel()
        yte = ysc.transform(y_test_participant[te].reshape(-1, 1)).ravel()
        preds.extend(_fit_predict(Xtr, ytr, Xte).tolist())
        ys.extend(yte.tolist())
    return pearsonr(preds, ys)[0], np.array(preds), np.array(ys)


def within_encoding(X_by_lang, d, froi="all", shift=0):
    """WITHIN condition for one layer: mean of the two training directions (A->B and B->A) per language."""
    rows = []
    for lang, X in X_by_lang.items():
        p1, p2 = d[LANGS[lang]].keys()
        y1, y2 = np.roll(d[LANGS[lang]][p1][froi], shift), np.roll(d[LANGS[lang]][p2][froi], shift)
        r1 = cross_participant_cv(X, y1, y2)[0]
        r2 = cross_participant_cv(X, y2, y1)[0]
        rows.append([lang, r1, r2, 0.5 * (r1 + r2)])
    return pd.DataFrame(rows, columns=["lang", "m1", "m2", "m"])


def across_encoding(X_by_lang, d, froi="all", shift=0, return_predictions=False):
    """ACROSS condition for one layer: for each held-out language, train on 90% of the data of all other
    languages (both participants) and predict the corresponding held-out 10% of the target language."""
    langs = list(X_by_lang)
    X = [X_by_lang[l] for l in langs]
    Y = {l: [np.roll(d[LANGS[l]][p][froi], shift) for p in d[LANGS[l]]] for l in langs}
    rows, all_preds = [], {}
    for i, test_lang in enumerate(langs):
        pred, t1, t2 = [], [], []
        for tr, te in KFold(n_splits=10, shuffle=False).split(X[0]):
            Xtr_ = np.concatenate([X[j][tr] for j in range(len(langs)) if j != i])
            ytr1 = np.concatenate([Y[langs[j]][0][tr] for j in range(len(langs)) if j != i])
            ytr2 = np.concatenate([Y[langs[j]][1][tr] for j in range(len(langs)) if j != i])
            Xtr, ytr = np.concatenate([Xtr_, Xtr_]), np.concatenate([ytr1, ytr2])  # two participants per language
            xs, ysc = StandardScaler(), StandardScaler()
            Xtr = xs.fit_transform(Xtr)
            ytr = ysc.fit_transform(ytr.reshape(-1, 1)).ravel()
            pred.extend(_fit_predict(Xtr, ytr, xs.transform(X[i][te])).tolist())
            t1.extend(ysc.transform(Y[test_lang][0][te].reshape(-1, 1)).ravel().tolist())
            t2.extend(ysc.transform(Y[test_lang][1][te].reshape(-1, 1)).ravel().tolist())
        r = 0.5 * (pearsonr(pred, t1)[0] + pearsonr(pred, t2)[0])  # evaluated on each participant, averaged
        rows.append([test_lang, r])
        all_preds[test_lang] = (np.array(pred), np.array(t1), np.array(t2))
    df = pd.DataFrame(rows, columns=["target_lang", "r"])
    return (df, all_preds) if return_predictions else df


# ---------------------------------------------------------------------------------------------------------
# Statistics (plot_encoding_mono.py / plot_encoding_multi.py)
# ---------------------------------------------------------------------------------------------------------
def r_to_z(r1, r2, n=130):
    """Fisher r-to-z difference between two correlations computed on n = 130 TRs."""
    return (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(2 * (1 / (n - 3)))


def stouffer(zs):
    z = np.sum(zs) / np.sqrt(len(zs))
    return z, 2 * norm.cdf(-abs(z))


def best_layer(layerwise, col):
    layers = sorted(layerwise)
    return layers[int(np.argmax([layerwise[l][col].mean() for l in layers]))]


def significance(layerwise, layerwise_shifted, col):
    """As in the paper: per-language Fisher z differences between the best layer of the real model and the
    best layer of each circularly shifted model, combined across languages and then across the four shifts
    with Stouffer's method."""
    test = layerwise[best_layer(layerwise, col)][col].values
    z_per_shift = []
    for shift in SHIFTS:
        rnd = layerwise_shifted[shift][best_layer(layerwise_shifted[shift], col)][col].values
        z_per_shift.append(stouffer(r_to_z(test, rnd))[0])
    return stouffer(z_per_shift)
