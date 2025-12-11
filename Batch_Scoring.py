"""
==============================================================================
Home Credit - 배치 스코어링 시스템 (Pipeline 연동 버전)
==============================================================================
입력: final_model_pipeline.pkl, application_test.csv (원본)
출력: scoring_results.csv (SK_ID_CURR, SCORE, GRADE, TOP3_FEATURES)
==============================================================================
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import shap
from datetime import datetime
from Pipeline_Manager import UltraFeatureTransformer, UltraEnsembleClassifier


warnings.filterwarnings('ignore')

print("=" * 80)
print("🎯 Home Credit - 배치 스코어링 (Integrated Pipeline Version)")
print("=" * 80)
print(f"실행 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 80)

# ==============================================================================
# 1. 통합 모델 파이프라인 로드
# ==============================================================================
print("\n[1/4] 통합 모델 파이프라인 로딩 중...")

try:
    # Manager가 생성한 통합 파일 하나만 로드하면 됩니다.
    pipeline = joblib.load('final_model_pipeline.pkl')
    print("✓ 'final_model_pipeline.pkl' 로드 완료")
    
    # 파이프라인 내부 구조 확인
    print(f"  └─ 단계: {list(pipeline.named_steps.keys())}")

except FileNotFoundError:
    print("❌ 오류: 'final_model_pipeline.pkl' 파일을 찾을 수 없습니다.")
    print("👉 먼저 'Pipeline_Manager.py'를 실행하여 모델 파일을 생성해주세요.")
    exit(1)

# ==============================================================================
# 2. 원본 데이터 로드 (전처리 된 파일 아님)
# ==============================================================================
print("\n[2/4] 원본 데이터 로드 (application_test.csv)...")

try:
    # 파이프라인 내부에 피처 엔지니어링이 포함되어 있으므로 '원본'을 넣어야 합니다.
    df_test = pd.read_csv('application_test.csv')
    
    # 결과 저장을 위해 ID 따로 백업
    if 'SK_ID_CURR' in df_test.columns:
        test_ids = df_test['SK_ID_CURR'].values
    else:
        print("⚠️ 경고: SK_ID_CURR 컬럼이 없습니다. 인덱스를 ID로 사용합니다.")
        test_ids = df_test.index.values
        
    print(f"✓ 데이터 로드 완료: {df_test.shape}")
    print("  (참고: 파이프라인 내부에서 보조 데이터(bureau 등)를 자동으로 병합합니다)")

except FileNotFoundError:
    print("❌ 오류: 'application_test.csv' 파일을 찾을 수 없습니다.")
    exit(1)

# ==============================================================================
# 3. 파이프라인 실행 (피처 엔지니어링 + 앙상블 예측)
# ==============================================================================
print("\n[3/4] 파이프라인 실행 (피처 생성 -> 앙상블 예측)...")

try:
    # .predict_proba()를 호출하면 내부적으로 다음이 자동 수행됨:
    # 1. UltraFeatureTransformer.transform() -> 피처 생성
    # 2. UltraEnsembleClassifier.predict_proba() -> 3개 모델 예측 및 가중치 합산
    final_scores = pipeline.predict_proba(df_test)[:, 1]
    
    print(f"✓ 스코어링 완료: {len(final_scores):,}건")

except Exception as e:
    print(f"❌ 예측 중 오류 발생: {e}")
    print("보조 데이터 파일(bureau.csv 등)이 같은 폴더에 있는지 확인해주세요.")
    exit(1)

# ==============================================================================
# 4. 등급 분류 및 SHAP 분석
# ==============================================================================
print("\n[4/4] 등급 산출 및 위험 요인(SHAP) 분석...")

def get_grade(score):
    if score < 0.2: return 'A (안전)'
    elif score < 0.4: return 'B (양호)'
    elif score < 0.6: return 'C (보통)'
    elif score < 0.8: return 'D (위험)'
    else: return 'E (고위험)'

grades = [get_grade(s) for s in final_scores]

# --- SHAP 분석을 위한 준비 ---
print("  → SHAP 분석을 위해 파이프라인 내부 데이터 추출 중...")

# 1) 파이프라인의 전처리 단계만 실행
transformer = pipeline.named_steps['feature_engineering']
X_transformed = transformer.transform(df_test)

# 2) 파이프라인의 분류기 단계에서 정보 추출
ensemble_clf = pipeline.named_steps['classifier']
xgb_model_inner = ensemble_clf.xgb_model
required_features = ensemble_clf.feature_names  # 학습 때 사용된 '정답' 컬럼 목록

# ✨ [중요] 컬럼 보정 (Alignment) 작업 추가 ✨
# 학습 데이터와 테스트 데이터의 컬럼 차이를 강제로 맞춥니다.
if required_features is not None:
    # 1. 학습엔 있었는데 테스트엔 없는 컬럼 -> 0으로 채워넣기
    missing_cols = set(required_features) - set(X_transformed.columns)
    for c in missing_cols:
        X_transformed[c] = 0
    
    # 2. 테스트엔 있는데 학습엔 없었던 쓸모없는 컬럼 -> 버리기
    extra_cols = set(X_transformed.columns) - set(required_features)
    if extra_cols:
        X_transformed = X_transformed.drop(columns=extra_cols)
    
    # 3. 컬럼 순서를 학습 때와 똑같이 정렬
    X_transformed = X_transformed[required_features]

print("  → 데이터 컬럼 보정 완료")

print("  → XGBoost 모델 기준으로 SHAP 값 계산 중...")
explainer = shap.TreeExplainer(xgb_model_inner)

# 데이터프레임 형태라면 값(values)만 추출해서 넘김
if isinstance(X_transformed, pd.DataFrame):
    X_shap_input = X_transformed.values
else:
    X_shap_input = X_transformed

# 이제 에러가 나지 않을 것입니다.
shap_values = explainer.shap_values(X_shap_input)

# 고객별 Top-3 요인 추출
top3_features_list = []
print("  → 개별 위험 요인 추출 중...")

for i in range(len(X_shap_input)):
    sv = shap_values[i]
    top_indices = np.argsort(np.abs(sv))[::-1][:3]
    
    top_feats = []
    for j in top_indices:
        feat_name = required_features[j] if required_features else f"Feature_{j}"
        val = sv[j]
        direction = "🔺" if val > 0 else "🔹"
        
        # 실제 값 가져오기 (원-핫 인코딩된 값이 1이면 해당 특성이 있다는 뜻)
        # feature_val = X_shap_input[i][j] 
        
        top_feats.append(f"{direction} {feat_name}")
    
    top3_features_list.append(" | ".join(top_feats))

# ==============================================================================
# 5. 결과 저장
# ==============================================================================
output_file = 'scoring_results.csv'

results = pd.DataFrame({
    'SK_ID_CURR': test_ids,
    'SCORE': final_scores,
    'GRADE': grades,
    'TOP3_FEATURES': top3_features_list
})

results.to_csv(output_file, index=False, encoding='utf-8-sig')

print("\n" + "=" * 80)
print(f"✅ 처리가 완료되었습니다.")
print(f"📂 결과 파일: {output_file}")
print("=" * 80)
print(results.head())