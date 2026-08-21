"""
Phishing URL Classifier - Training Script
------------------------------------------
Trains a Logistic Regression (+ Random Forest as a benchmark) on YOUR
labeled URL dataset, and exports a small JSON file of plain linear
weights that the browser-based phishing detector can load and run
100% client-side (no backend, no server, no API key).

REQUIREMENTS
    pip install pandas scikit-learn joblib

USAGE
    python train_model.py --csv your_dataset.csv --url-col url --label-col label --phishing-value 1

Your CSV just needs two columns: one with the raw URL string, one with
a label. If your labels aren't already 0/1, tell the script which
value means "phishing" with --phishing-value, e.g.:
    --phishing-value phishing        (if labels are text)
    --phishing-value -1              (classic UCI/ISCX phishing datasets use -1=phishing, 1=legit)
    --phishing-value 1               (default, most Kaggle sets use 1=phishing, 0=legit)

OUTPUT
    model_weights.json  -> drop this next to index.html, refresh the page, done.
    model.pkl           -> full sklearn pipeline, if you want a Python/FastAPI backend later.
"""

import argparse, json, math, re
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
import joblib

# ---- Same heuristic vocabulary as the web app, so features line up ----
SUSPICIOUS_TLDS = {'zip','top','xyz','club','support','gq','tk','ml','cf','work','click',
                    'country','kim','men','loan','win','icu','rest','fit','cam','buzz','bid'}
SHORTENERS = {'bit.ly','tinyurl.com','t.co','goo.gl','ow.ly','is.gd','buff.ly','rebrand.ly','cutt.ly','shorturl.at'}
SUSPICIOUS_KEYWORDS = ['verify','update','secure','account','login','signin','confirm','suspend',
                        'banking','password','unlock','recover','billing','support']
REDIRECT_PARAMS = {'url','redirect','redirecturl','next','dest','destination','continue',
                    'return','returnurl','target','out','u','r','goto'}
DANGEROUS_EXT = re.compile(r'\.(exe|scr|bat|cmd|msi|apk|jar|vbs|ps1|jsx?)(\?|#|$)', re.I)

FEATURE_NAMES = [
    'url_length','num_dots','num_hyphens','num_at','num_digits','num_subdomains',
    'has_ip','has_https','has_punycode','suspicious_tld','is_shortener',
    'num_suspicious_keywords','url_entropy','path_length','num_query_params',
    'has_redirect_param','num_percent_encoded','has_dangerous_ext','domain_length',
]


def shannon_entropy(s):
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def extract_features(raw_url):
    url = str(raw_url).strip()
    if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.\-]*:', url):
        url = 'http://' + url
    try:
        u = urlparse(url)
    except Exception:
        u = urlparse('http://invalid.invalid')

    host = (u.hostname or '').lower()
    labels = host.split('.') if host else []
    path = u.path or ''
    query = u.query or ''
    lower_full = url.lower()
    ipv4 = bool(re.match(r'^(\d{1,3}\.){3}\d{1,3}$', host))
    tld = labels[-1] if labels else ''
    qparams = parse_qs(query)
    has_redirect = any(
        k.lower() in REDIRECT_PARAMS and v and re.match(r'^https?(%3a%2f%2f|://)', v[0], re.I)
        for k, v in qparams.items()
    )

    return {
        'url_length': len(url),
        'num_dots': host.count('.'),
        'num_hyphens': host.count('-'),
        'num_at': url.count('@'),
        'num_digits': sum(c.isdigit() for c in url),
        'num_subdomains': max(len(labels) - 2, 0),
        'has_ip': int(ipv4),
        'has_https': int(u.scheme == 'https'),
        'has_punycode': int('xn--' in host),
        'suspicious_tld': int(tld in SUSPICIOUS_TLDS),
        'is_shortener': int(host in SHORTENERS or any(host.endswith('.' + s) for s in SHORTENERS)),
        'num_suspicious_keywords': sum(k in lower_full for k in SUSPICIOUS_KEYWORDS),
        'url_entropy': shannon_entropy(url),
        'path_length': len(path),
        'num_query_params': len(qparams),
        'has_redirect_param': int(has_redirect),
        'num_percent_encoded': len(re.findall(r'%[0-9a-fA-F]{2}', url)),
        'has_dangerous_ext': int(bool(DANGEROUS_EXT.search(path))),
        'domain_length': len(host),
    }


def load_dataset(path, url_col, label_col, phishing_value):
    df = pd.read_csv(path)
    if url_col not in df.columns or label_col not in df.columns:
        raise SystemExit(
            f"CSV must contain columns '{url_col}' and '{label_col}'. Found columns: {list(df.columns)}\n"
            f"Pass --url-col / --label-col to match your file."
        )
    df = df[[url_col, label_col]].dropna()
    df['label'] = (
        df[label_col].astype(str).str.strip().str.lower() == str(phishing_value).strip().lower()
    ).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', required=True, help='Path to your labeled URL dataset (CSV)')
    ap.add_argument('--url-col', default='url', help='Column name containing the URL (default: url)')
    ap.add_argument('--label-col', default='label', help='Column name containing the label (default: label)')
    ap.add_argument('--phishing-value', default='1', help='Value in the label column that means "phishing" (default: 1)')
    ap.add_argument('--out-json', default='model_weights.json', help='Output path for browser-ready weights')
    ap.add_argument('--out-pkl', default='model.pkl', help='Output path for the full sklearn pipeline')
    args = ap.parse_args()

    print(f"Loading {args.csv} ...")
    df = load_dataset(args.csv, args.url_col, args.label_col, args.phishing_value)
    print(f"Loaded {len(df)} rows -> phishing: {df['label'].sum()} | legitimate: {(df['label'] == 0).sum()}")
    if df['label'].nunique() < 2:
        raise SystemExit(
            "Only one class found after mapping labels. Double-check --phishing-value matches "
            "what actually appears in your label column."
        )

    print("Extracting features ...")
    feats = df[args.url_col].apply(extract_features).apply(pd.Series)
    X = feats[FEATURE_NAMES].values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("\nTraining Logistic Regression (this becomes the browser model) ...")
    logreg = LogisticRegression(max_iter=2000, class_weight='balanced')
    logreg.fit(X_train_s, y_train)
    lr_pred = logreg.predict(X_test_s)
    lr_proba = logreg.predict_proba(X_test_s)[:, 1]
    print("--- Logistic Regression ---")
    print(classification_report(y_test, lr_pred, target_names=['legitimate', 'phishing']))
    print(f"Accuracy: {accuracy_score(y_test, lr_pred):.4f}   ROC-AUC: {roc_auc_score(y_test, lr_proba):.4f}")

    print("\nTraining Random Forest (accuracy benchmark only, not exported to the browser) ...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    print("--- Random Forest ---")
    print(classification_report(y_test, rf_pred, target_names=['legitimate', 'phishing']))
    print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}   ROC-AUC: {roc_auc_score(y_test, rf_proba):.4f}")

    # Fold the StandardScaler into the logistic regression coefficients so the
    # browser only needs one dot product: sigmoid(sum(w_i * raw_feature_i) + b)
    w_scaled = logreg.coef_[0]
    b_scaled = logreg.intercept_[0]
    mean, scale = scaler.mean_, scaler.scale_
    w_raw = w_scaled / scale
    b_raw = b_scaled - np.sum(w_scaled * mean / scale)

    export = {
        'feature_names': FEATURE_NAMES,
        'weights': w_raw.tolist(),
        'bias': float(b_raw),
        'trained_on_rows': int(len(df)),
        'test_accuracy': float(accuracy_score(y_test, lr_pred)),
        'test_roc_auc': float(roc_auc_score(y_test, lr_proba)),
    }
    with open(args.out_json, 'w') as f:
        json.dump(export, f, indent=2)
    joblib.dump({'model': logreg, 'scaler': scaler, 'rf': rf, 'features': FEATURE_NAMES}, args.out_pkl)

    print(f"\nSaved browser-ready weights -> {args.out_json}")
    print(f"Saved full sklearn pipeline  -> {args.out_pkl}")
    print("\nNext step: drop model_weights.json in the same folder as index.html and refresh the page.")


if __name__ == '__main__':
    main()
