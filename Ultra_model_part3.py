# ==============================================================================
# Home Credit Default Risk - ULTRA Model (Target: 0.8+ AUC)
# Part 3: 고급 앙상블 모델링 및 최적화
# ==============================================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import gc

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import optuna
import joblib

print("=" * 80)
print("🚀 ULTRA Model - Part 3: 고급 앙상블 모델링")
print("=" * 80)

# Part 2 데이터 로드
print("\n[1/6] Part 2 데이터 로딩...")
df = pd.read_pickle('ultra_model_part2_output.pkl')
print(f"✓ 데이터 로드 완료: {df.shape}")

# ==============================================================================
# 1. 데이터 준비
# ==============================================================================
print("\n[2/6] 데이터 전처리 및 분할...")

# 타겟과 ID 분리
train_df = df[df['TARGET'].notna()].copy()
test_df = df[df['TARGET'].isna()].copy()

X = train_df.drop(['TARGET', 'SK_ID_CURR'], axis=1)
y = train_df['TARGET']
X_test = test_df.drop(['TARGET', 'SK_ID_CURR'], axis=1) if len(test_df) > 0 else pd.DataFrame()
test_ids = test_df['SK_ID_CURR'] if len(test_df) > 0 else pd.Series()

print(f"✓ Train shape: {X.shape}, Test shape: {X_test.shape}")

# 테스트 데이터가 없는 경우 경고
has_test_data = len(X_test) > 0
if not has_test_data:
    print("⚠️  경고: 테스트 데이터가 없습니다. 모델 학습만 진행됩니다.")
    print("   → application_test.csv를 추가하고 Part 1부터 다시 실행하면 예측을 생성할 수 있습니다.")

# 카테고리 컬럼 처리
cat_columns = X.select_dtypes(include=['object']).columns.tolist()
print(f"✓ 카테고리 컬럼 수: {len(cat_columns)}")

# 카테고리를 숫자로 인코딩 (LightGBM, XGBoost용)
for col in cat_columns:
    X[col] = X[col].astype('category').cat.codes
    if has_test_data:
        X_test[col] = X_test[col].astype('category').cat.codes

# 결측치 처리
X = X.fillna(-999)
if has_test_data:
    X_test = X_test.fillna(-999)

# Feature 이름 정리 (특수문자 제거)
X.columns = X.columns.str.replace('[^A-Za-z0-9_]', '_', regex=True)
if has_test_data:
    X_test.columns = X_test.columns.str.replace('[^A-Za-z0-9_]', '_', regex=True)

print(f"✓ 최종 피처 개수: {X.shape[1]}")

# ==============================================================================
# 2. 모델별 하이퍼파라미터 최적화 (Optuna)
# ==============================================================================
print("\n[3/6] 하이퍼파라미터 최적화 (Optuna)...")

# 5-Fold Cross Validation 설정
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# XGBoost 최적화
def objective_xgb(trial):
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        'random_state': 42,
        'tree_method': 'hist',
        'eval_metric': 'auc'
    }
    
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = XGBClassifier(**params)
        model.fit(X_train, y_train, 
                 eval_set=[(X_val, y_val)],
                 verbose=False)
        
        pred = model.predict_proba(X_val)[:, 1]
        scores.append(roc_auc_score(y_val, pred))
    
    return np.mean(scores)

print("\n  → XGBoost 최적화 중...")
study_xgb = optuna.create_study(direction='maximize', study_name='xgb_optimization')
study_xgb.optimize(objective_xgb, n_trials=30, show_progress_bar=True)
best_xgb_params = study_xgb.best_params
print(f"  ✓ XGBoost Best AUC: {study_xgb.best_value:.5f}")

# LightGBM 최적화
def objective_lgb(trial):
    params = {
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
        'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        'random_state': 42,
        'verbose': -1
    }
    
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train,
                 eval_set=[(X_val, y_val)],
                 callbacks=[])
        
        pred = model.predict_proba(X_val)[:, 1]
        scores.append(roc_auc_score(y_val, pred))
    
    return np.mean(scores)

print("\n  → LightGBM 최적화 중...")
study_lgb = optuna.create_study(direction='maximize', study_name='lgb_optimization')
study_lgb.optimize(objective_lgb, n_trials=30, show_progress_bar=True)
best_lgb_params = study_lgb.best_params
print(f"  ✓ LightGBM Best AUC: {study_lgb.best_value:.5f}")

# CatBoost 최적화
def objective_cat(trial):
    params = {
        'depth': trial.suggest_int('depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
        'iterations': trial.suggest_int('iterations', 500, 2000),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        'border_count': trial.suggest_int('border_count', 32, 255),
        'random_seed': 42,
        'verbose': False
    }
    
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train,
                 eval_set=(X_val, y_val),
                 verbose=False)
        
        pred = model.predict_proba(X_val)[:, 1]
        scores.append(roc_auc_score(y_val, pred))
    
    return np.mean(scores)

print("\n  → CatBoost 최적화 중...")
study_cat = optuna.create_study(direction='maximize', study_name='cat_optimization')
study_cat.optimize(objective_cat, n_trials=30, show_progress_bar=True)
best_cat_params = study_cat.best_params
print(f"  ✓ CatBoost Best AUC: {study_cat.best_value:.5f}")

# ==============================================================================
# 3. 최종 모델 학습 및 스태킹 앙상블
# ==============================================================================
print("\n[4/6] 최종 모델 학습 및 스태킹 앙상블...")

# Out-of-fold predictions 저장
oof_xgb = np.zeros(len(X))
oof_lgb = np.zeros(len(X))
oof_cat = np.zeros(len(X))

# Test predictions 저장 (테스트 데이터가 있는 경우만)
if has_test_data:
    test_preds_xgb = np.zeros(len(X_test))
    test_preds_lgb = np.zeros(len(X_test))
    test_preds_cat = np.zeros(len(X_test))

# 각 fold별 학습
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):
    print(f"\n  Fold {fold}/5 학습 중...")
    
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # XGBoost
    xgb_model = XGBClassifier(**best_xgb_params, random_state=42, tree_method='hist', eval_metric='auc')
    xgb_model.fit(X_train, y_train, 
                  eval_set=[(X_val, y_val)],
                  verbose=False)
    oof_xgb[val_idx] = xgb_model.predict_proba(X_val)[:, 1]
    if has_test_data:
        test_preds_xgb += xgb_model.predict_proba(X_test)[:, 1] / 5
    
    # LightGBM
    lgb_model = LGBMClassifier(**best_lgb_params, random_state=42, verbose=-1)
    lgb_model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  callbacks=[])
    oof_lgb[val_idx] = lgb_model.predict_proba(X_val)[:, 1]
    if has_test_data:
        test_preds_lgb += lgb_model.predict_proba(X_test)[:, 1] / 5
    
    # CatBoost
    cat_model = CatBoostClassifier(**best_cat_params, random_seed=42, verbose=False)
    cat_model.fit(X_train, y_train,
                  eval_set=(X_val, y_val),
                  verbose=False)
    oof_cat[val_idx] = cat_model.predict_proba(X_val)[:, 1]
    if has_test_data:
        test_preds_cat += cat_model.predict_proba(X_test)[:, 1] / 5
    
    # Fold별 앙상블 성능
    fold_pred = (oof_xgb[val_idx] + oof_lgb[val_idx] + oof_cat[val_idx]) / 3
    fold_auc = roc_auc_score(y_val, fold_pred)
    fold_scores.append(fold_auc)
    print(f"  ✓ Fold {fold} AUC: {fold_auc:.5f}")

# ==============================================================================
# 4. 최적 가중치 앙상블 찾기
# ==============================================================================
print("\n[5/6] 최적 가중치 앙상블 탐색...")

best_weights = None
best_auc = 0

# Grid search로 최적 가중치 찾기
for w1 in np.arange(0.2, 0.5, 0.05):
    for w2 in np.arange(0.2, 0.5, 0.05):
        w3 = 1 - w1 - w2
        if w3 < 0.2 or w3 > 0.5:
            continue
        
        ensemble_pred = w1 * oof_xgb + w2 * oof_lgb + w3 * oof_cat
        auc = roc_auc_score(y, ensemble_pred)
        
        if auc > best_auc:
            best_auc = auc
            best_weights = (w1, w2, w3)

print(f"\n✓ 최적 가중치: XGB={best_weights[0]:.3f}, LGB={best_weights[1]:.3f}, CAT={best_weights[2]:.3f}")
print(f"✓ 최종 CV AUC: {best_auc:.5f} (±{np.std(fold_scores):.5f})")

# ==============================================================================
# 5. 최종 예측 및 제출 파일 생성
# ==============================================================================
print("\n[6/6] 최종 예측 생성...")

if has_test_data:
    # 최적 가중치로 테스트 예측
    final_test_pred = (
        best_weights[0] * test_preds_xgb +
        best_weights[1] * test_preds_lgb +
        best_weights[2] * test_preds_cat
    )

    # 제출 파일 생성
    submission = pd.DataFrame({
        'SK_ID_CURR': test_ids,
        'TARGET': final_test_pred
    })
    submission.to_csv('ultra_submission.csv', index=False)
    print(f"✓ 제출 파일 저장: ultra_submission.csv")
else:
    print("⚠️  테스트 데이터가 없어 제출 파일을 생성하지 않았습니다.")

# ==============================================================================
# 6. 모델 저장
# ==============================================================================
print("\n모델 및 설정 저장 중...")

# 최종 전체 데이터로 재학습
print("  → 전체 데이터로 최종 모델 재학습...")

final_xgb = XGBClassifier(**best_xgb_params, random_state=42, tree_method='hist', eval_metric='auc')
final_xgb.fit(X, y, verbose=False)

final_lgb = LGBMClassifier(**best_lgb_params, random_state=42, verbose=-1)
final_lgb.fit(X, y)

final_cat = CatBoostClassifier(**best_cat_params, random_seed=42, verbose=False)
final_cat.fit(X, y, verbose=False)

# 모델 저장
joblib.dump(final_xgb, 'ultra_model_xgb.pkl')
joblib.dump(final_lgb, 'ultra_model_lgb.pkl')
joblib.dump(final_cat, 'ultra_model_cat.pkl')

# 앙상블 가중치 저장
joblib.dump(best_weights, 'ultra_ensemble_weights.pkl')

# 피처 이름 저장
joblib.dump(X.columns.tolist(), 'ultra_feature_names.pkl')

print("✓ 모델 저장 완료:")
print("  - ultra_model_xgb.pkl")
print("  - ultra_model_lgb.pkl")
print("  - ultra_model_cat.pkl")
print("  - ultra_ensemble_weights.pkl")
print("  - ultra_feature_names.pkl")

# ==============================================================================
# 7. 성능 요약 및 피처 중요도
# ==============================================================================
print("\n" + "=" * 80)
print("📊 최종 성능 요약")
print("=" * 80)
print(f"\n개별 모델 성능:")
print(f"  - XGBoost:  {roc_auc_score(y, oof_xgb):.5f}")
print(f"  - LightGBM: {roc_auc_score(y, oof_lgb):.5f}")
print(f"  - CatBoost: {roc_auc_score(y, oof_cat):.5f}")
print(f"\n앙상블 성능:")
print(f"  - 최종 CV AUC: {best_auc:.5f} (±{np.std(fold_scores):.5f})")
print(f"  - Fold별 AUC: {fold_scores}")

# Top 20 피처 중요도 (XGBoost 기준)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': final_xgb.feature_importances_
}).sort_values('importance', ascending=False).head(20)

print(f"\n🎯 Top 20 중요 피처:")
for idx, row in feature_importance.iterrows():
    print(f"  {row['feature'][:50]:50s}: {row['importance']:.4f}")

print("\n" + "=" * 80)
print("✅ ULTRA Model 완료!")
print("=" * 80)

if has_test_data:
    print(f"\n다음 단계:")
    print(f"  1. ultra_submission.csv 파일을 제출하세요")
    print(f"  2. 목표 AUC 0.8+ 달성 여부를 확인하세요")
    print(f"  3. 추가 개선이 필요하면 피처 엔지니어링을 더 진행하세요")
else:
    print(f"\n참고:")
    print(f"  - 모델은 성공적으로 학습되었습니다 (CV AUC: {best_auc:.5f})")
    print(f"  - 예측을 생성하려면:")
    print(f"    1. application_test.csv를 추가하세요")
    print(f"    2. Part 1부터 다시 실행하세요")
    print(f"    3. 또는 batch_predict.py를 사용하여 새 데이터를 예측하세요")

print("=" * 80)