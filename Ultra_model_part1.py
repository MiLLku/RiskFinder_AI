# ==============================================================================
# Home Credit Default Risk - ULTRA Model (Target: 0.8+ AUC)
# Part 1: 데이터 로딩 및 고급 피처 엔지니어링
# ==============================================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import joblib
import gc

print("=" * 80)
print("🚀 ULTRA Home Credit Model - Target: 0.8+ AUC")
print("=" * 80)

# ==============================================================================
# 1. 데이터 로드
# ==============================================================================
print("\n[1/10] 데이터 로딩 중...")
try:
    df = pd.read_csv('application_train.csv')
    print(f"✓ Main train data: {df.shape}")
    
    # Test 데이터 로드 및 병합
    try:
        df_test = pd.read_csv('application_test.csv')
        print(f"✓ Main test data: {df_test.shape}")
        # Train과 Test를 합쳐서 같은 피처 엔지니어링 적용
        df = pd.concat([df, df_test], axis=0, ignore_index=True)
        print(f"✓ Combined data: {df.shape}")
    except FileNotFoundError:
        print(f"⚠️  application_test.csv를 찾을 수 없습니다. Train 데이터만 사용합니다.")
    
    prev_app = pd.read_csv('previous_application.csv')
    print(f"✓ Previous application: {prev_app.shape}")
    
    bureau = pd.read_csv('bureau.csv')
    print(f"✓ Bureau: {bureau.shape}")
    
    bureau_balance = pd.read_csv('bureau_balance.csv')
    print(f"✓ Bureau balance: {bureau_balance.shape}")
    
    installments = pd.read_csv('installments_payments.csv')
    print(f"✓ Installments: {installments.shape}")
    
    credit_card = pd.read_csv('credit_card_balance.csv')
    print(f"✓ Credit card: {credit_card.shape}")
    
    pos_cash = pd.read_csv('POS_CASH_balance.csv')
    print(f"✓ POS CASH: {pos_cash.shape}")
    
except FileNotFoundError as e:
    print(f"❌ Error: {e.filename} 파일을 찾을 수 없습니다.")
    exit()

# ==============================================================================
# 2. 기본 피처 엔지니어링 (원본 데이터)
# ==============================================================================
print("\n[2/10] 기본 피처 엔지니어링...")

# 나이 계산 (일 단위를 년으로)
df['AGE'] = -df['DAYS_BIRTH'] // 365
df['YEARS_EMPLOYED'] = -df['DAYS_EMPLOYED'] // 365
df['YEARS_EMPLOYED'] = df['YEARS_EMPLOYED'].clip(upper=60)  # 이상치 제거

# 소득 대비 비율
df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1)
df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] + 1)
df['GOODS_PRICE_INCOME_RATIO'] = df['AMT_GOODS_PRICE'] / (df['AMT_INCOME_TOTAL'] + 1)

# 신용 관련 비율
df['CREDIT_TO_GOODS_RATIO'] = df['AMT_CREDIT'] / (df['AMT_GOODS_PRICE'] + 1)
df['ANNUITY_TO_CREDIT_RATIO'] = df['AMT_ANNUITY'] / (df['AMT_CREDIT'] + 1)

# 가족 단위 소득
df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / (df['CNT_FAM_MEMBERS'] + 1)
df['INCOME_PER_CHILD'] = df['AMT_INCOME_TOTAL'] / (df['CNT_CHILDREN'] + 1)

# EXT_SOURCE 조합 (매우 강력한 피처)
df['EXT_SOURCE_MEAN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
df['EXT_SOURCE_STD'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].std(axis=1)
df['EXT_SOURCE_MAX'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].max(axis=1)
df['EXT_SOURCE_MIN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].min(axis=1)

# EXT_SOURCE 곱셈 피처 (비선형 관계)
df['EXT_SOURCE_MUL'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2'] * df['EXT_SOURCE_3']
df['EXT_SOURCE_1_2'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2']
df['EXT_SOURCE_1_3'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_3']
df['EXT_SOURCE_2_3'] = df['EXT_SOURCE_2'] * df['EXT_SOURCE_3']

# 문서 제출 개수
doc_cols = [col for col in df.columns if 'FLAG_DOCUMENT' in col]
df['DOC_COUNT'] = df[doc_cols].sum(axis=1)

# 연락처 다양성
contact_cols = ['FLAG_MOBIL', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE', 'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL']
df['CONTACT_COUNT'] = df[contact_cols].sum(axis=1)

# 지역 불일치 점수
region_cols = ['REG_REGION_NOT_LIVE_REGION', 'REG_REGION_NOT_WORK_REGION', 'LIVE_REGION_NOT_WORK_REGION',
               'REG_CITY_NOT_LIVE_CITY', 'REG_CITY_NOT_WORK_CITY', 'LIVE_CITY_NOT_WORK_CITY']
df['REGION_MISMATCH_SCORE'] = df[region_cols].sum(axis=1)

# 건물 정보 집계
building_avg_cols = [col for col in df.columns if 'AVG' in col and 'APARTMENTS' not in col]
building_mode_cols = [col for col in df.columns if 'MODE' in col and col not in ['FONDKAPREMONT_MODE', 'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE', 'EMERGENCYSTATE_MODE']]
building_medi_cols = [col for col in df.columns if 'MEDI' in col]

df['BUILDING_AVG_MEAN'] = df[building_avg_cols].mean(axis=1)
df['BUILDING_MODE_MEAN'] = df[building_mode_cols].mean(axis=1)
df['BUILDING_MEDI_MEAN'] = df[building_medi_cols].mean(axis=1)

print(f"✓ 기본 피처 추가 완료: {df.shape}")

# ==============================================================================
# 3. Previous Application 고급 피처
# ==============================================================================
print("\n[3/10] Previous Application 고급 피처...")

# 기본 집계
prev_agg = prev_app.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'count',
    'AMT_APPLICATION': ['mean', 'max', 'min', 'std'],
    'AMT_CREDIT': ['mean', 'max', 'min', 'std'],
    'AMT_ANNUITY': ['mean', 'std'],
    'AMT_DOWN_PAYMENT': ['mean', 'max'],
    'RATE_DOWN_PAYMENT': ['mean', 'std'],
    'DAYS_DECISION': ['mean', 'min', 'max', 'std'],
    'CNT_PAYMENT': ['mean', 'max'],
    'RATE_INTEREST_PRIMARY': ['mean', 'max'],
    'RATE_INTEREST_PRIVILEGED': ['mean', 'max']
}).reset_index()
prev_agg.columns = ['SK_ID_CURR'] + ['prev_' + '_'.join(col).strip('_') for col in prev_agg.columns[1:]]

# 승인/거절 비율
prev_app['IS_APPROVED'] = (prev_app['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)
prev_app['IS_REFUSED'] = (prev_app['NAME_CONTRACT_STATUS'] == 'Refused').astype(int)
prev_app['IS_CANCELED'] = (prev_app['NAME_CONTRACT_STATUS'] == 'Canceled').astype(int)

prev_status_agg = prev_app.groupby('SK_ID_CURR').agg({
    'IS_APPROVED': 'sum',
    'IS_REFUSED': 'sum',
    'IS_CANCELED': 'sum'
}).reset_index()
prev_status_agg['prev_approval_rate'] = prev_status_agg['IS_APPROVED'] / (prev_status_agg['IS_APPROVED'] + prev_status_agg['IS_REFUSED'] + prev_status_agg['IS_CANCELED'] + 1e-6)
prev_status_agg['prev_refusal_rate'] = prev_status_agg['IS_REFUSED'] / (prev_status_agg['IS_APPROVED'] + prev_status_agg['IS_REFUSED'] + prev_status_agg['IS_CANCELED'] + 1e-6)

# 신청금액 대비 승인금액
prev_app['CREDIT_TO_APPLICATION_RATIO'] = prev_app['AMT_CREDIT'] / (prev_app['AMT_APPLICATION'] + 1)
prev_ratio = prev_app.groupby('SK_ID_CURR')['CREDIT_TO_APPLICATION_RATIO'].agg(['mean', 'std', 'max', 'min']).reset_index()
prev_ratio.columns = ['SK_ID_CURR', 'prev_credit_app_ratio_mean', 'prev_credit_app_ratio_std', 'prev_credit_app_ratio_max', 'prev_credit_app_ratio_min']

# 최근 vs 과거 패턴
prev_app_sorted = prev_app.sort_values('DAYS_DECISION')
prev_recent = prev_app_sorted.groupby('SK_ID_CURR').tail(3)
prev_old = prev_app_sorted.groupby('SK_ID_CURR').head(3)

prev_recent_agg = prev_recent.groupby('SK_ID_CURR').agg({
    'AMT_APPLICATION': 'mean',
    'DAYS_DECISION': 'mean',
    'IS_APPROVED': 'mean'
}).reset_index()
prev_recent_agg.columns = ['SK_ID_CURR', 'prev_recent_amt_app', 'prev_recent_days_decision', 'prev_recent_approval_rate']

prev_old_agg = prev_old.groupby('SK_ID_CURR').agg({
    'AMT_APPLICATION': 'mean',
    'IS_APPROVED': 'mean'
}).reset_index()
prev_old_agg.columns = ['SK_ID_CURR', 'prev_old_amt_app', 'prev_old_approval_rate']

# 신청 다양성
prev_diversity = prev_app.groupby('SK_ID_CURR').agg({
    'NAME_CONTRACT_TYPE': 'nunique',
    'NAME_PRODUCT_TYPE': 'nunique',
    'CHANNEL_TYPE': 'nunique'
}).reset_index()
prev_diversity.columns = ['SK_ID_CURR', 'prev_contract_type_div', 'prev_product_type_div', 'prev_channel_type_div']

# 병합
df = pd.merge(df, prev_agg, on='SK_ID_CURR', how='left')
df = pd.merge(df, prev_status_agg[['SK_ID_CURR', 'prev_approval_rate', 'prev_refusal_rate']], on='SK_ID_CURR', how='left')
df = pd.merge(df, prev_ratio, on='SK_ID_CURR', how='left')
df = pd.merge(df, prev_recent_agg, on='SK_ID_CURR', how='left')
df = pd.merge(df, prev_old_agg, on='SK_ID_CURR', how='left')
df = pd.merge(df, prev_diversity, on='SK_ID_CURR', how='left')

# 최근 vs 과거 변화율
df['prev_amt_app_change'] = (df['prev_recent_amt_app'] - df['prev_old_amt_app']) / (df['prev_old_amt_app'] + 1)
df['prev_approval_change'] = df['prev_recent_approval_rate'] - df['prev_old_approval_rate']

print(f"✓ Previous application 피처 추가: {df.shape}")
del prev_app, prev_agg, prev_status_agg, prev_ratio, prev_recent, prev_old, prev_recent_agg, prev_old_agg, prev_diversity, prev_app_sorted
gc.collect()

# ==============================================================================
# 4. Bureau 초고급 피처
# ==============================================================================
print("\n[4/10] Bureau 초고급 피처...")

# Bureau Balance 상태 집계
bureau_balance_status = pd.get_dummies(bureau_balance['STATUS'], prefix='bb_status')
bureau_balance_with_status = pd.concat([bureau_balance[['SK_ID_BUREAU', 'MONTHS_BALANCE']], bureau_balance_status], axis=1)
bureau_balance_agg = bureau_balance_with_status.groupby('SK_ID_BUREAU').agg({
    'MONTHS_BALANCE': ['count', 'min', 'max'],
    **{col: 'sum' for col in bureau_balance_status.columns}
}).reset_index()
bureau_balance_agg.columns = ['SK_ID_BUREAU'] + ['bb_' + '_'.join(col).strip('_') if col[0] == 'MONTHS_BALANCE' else col[0] for col in bureau_balance_agg.columns[1:]]

# 최근 6개월, 12개월, 24개월 상태
for months in [6, 12, 24]:
    bb_recent = bureau_balance[bureau_balance['MONTHS_BALANCE'] >= -months]
    bb_recent_status = pd.get_dummies(bb_recent['STATUS'], prefix=f'bb_{months}m')
    bb_recent_with_id = pd.concat([bb_recent[['SK_ID_BUREAU']], bb_recent_status], axis=1)
    bb_recent_agg = bb_recent_with_id.groupby('SK_ID_BUREAU').sum().reset_index()
    bureau_balance_agg = pd.merge(bureau_balance_agg, bb_recent_agg, on='SK_ID_BUREAU', how='left')

# Bureau에 병합
bureau = pd.merge(bureau, bureau_balance_agg, on='SK_ID_BUREAU', how='left')

# 연체 및 부채 비율
bureau['OVERDUE_RATIO'] = bureau['AMT_CREDIT_SUM_OVERDUE'] / (bureau['AMT_CREDIT_SUM'] + 1)
bureau['DEBT_RATIO'] = bureau['AMT_CREDIT_SUM_DEBT'] / (bureau['AMT_CREDIT_SUM'] + 1)
bureau['CREDIT_UTILIZATION'] = bureau['AMT_CREDIT_SUM_DEBT'] / (bureau['AMT_CREDIT_SUM_LIMIT'] + 1)

# 신용 나이
bureau['CREDIT_AGE'] = -bureau['DAYS_CREDIT'] // 365
bureau['CREDIT_ENDDATE_YEARS'] = bureau['DAYS_CREDIT_ENDDATE'] // 365

# 신용 타입 다양성
bureau_diversity = bureau.groupby('SK_ID_CURR')['CREDIT_TYPE'].nunique().reset_index(name='bureau_credit_type_count')
bureau_currency_diversity = bureau.groupby('SK_ID_CURR')['CREDIT_CURRENCY'].nunique().reset_index(name='bureau_currency_count')

# Bureau 기본 집계 (확장)
bureau_agg = bureau.groupby('SK_ID_CURR').agg({
    'SK_ID_BUREAU': 'count',
    'DAYS_CREDIT': ['mean', 'min', 'max', 'std'],
    'CREDIT_DAY_OVERDUE': ['mean', 'max', 'sum'],
    'DAYS_CREDIT_ENDDATE': ['mean', 'min', 'max'],
    'DAYS_ENDDATE_FACT': ['mean', 'min'],
    'AMT_CREDIT_MAX_OVERDUE': ['max', 'mean'],
    'AMT_CREDIT_SUM': ['mean', 'sum', 'max'],
    'AMT_CREDIT_SUM_DEBT': ['mean', 'sum', 'max'],
    'AMT_CREDIT_SUM_LIMIT': ['mean', 'sum', 'max'],
    'AMT_CREDIT_SUM_OVERDUE': ['sum', 'max', 'mean'],
    'OVERDUE_RATIO': ['mean', 'max'],
    'DEBT_RATIO': ['mean', 'max'],
    'CREDIT_UTILIZATION': ['mean', 'max'],
    'CREDIT_AGE': ['mean', 'max'],
    'bb_MONTHS_BALANCE_count': 'sum',
    'bb_status_0': 'sum',
    'bb_status_1': 'sum',
    'bb_status_2': 'sum',
    'bb_status_3': 'sum',
    'bb_status_4': 'sum',
    'bb_status_5': 'sum',
    'bb_status_C': 'sum',
    'bb_status_X': 'sum'
}).reset_index()
bureau_agg.columns = ['SK_ID_CURR'] + ['bureau_' + '_'.join(col).strip('_') for col in bureau_agg.columns[1:]]

# CREDIT_ACTIVE 상태
bureau_active_dummies = pd.get_dummies(bureau['CREDIT_ACTIVE'], prefix='bureau_active')
bureau_with_active = pd.concat([bureau[['SK_ID_CURR']], bureau_active_dummies], axis=1)
bureau_active_agg = bureau_with_active.groupby('SK_ID_CURR').sum().reset_index()

# CREDIT_TYPE 원핫인코딩
bureau_type_dummies = pd.get_dummies(bureau['CREDIT_TYPE'], prefix='bureau_type')
bureau_with_type = pd.concat([bureau[['SK_ID_CURR']], bureau_type_dummies], axis=1)
bureau_type_agg = bureau_with_type.groupby('SK_ID_CURR').sum().reset_index()

df = pd.merge(df, bureau_agg, on='SK_ID_CURR', how='left')
df = pd.merge(df, bureau_diversity, on='SK_ID_CURR', how='left')
df = pd.merge(df, bureau_currency_diversity, on='SK_ID_CURR', how='left')
df = pd.merge(df, bureau_active_agg, on='SK_ID_CURR', how='left')
df = pd.merge(df, bureau_type_agg, on='SK_ID_CURR', how='left')

print(f"✓ Bureau 피처 추가: {df.shape}")
del bureau, bureau_balance, bureau_balance_agg, bureau_agg, bureau_diversity, bureau_currency_diversity, bureau_active_agg, bureau_type_agg
gc.collect()

print("\n✅ Part 1 완료! 다음 Part 2를 실행하세요.")
print(f"현재 피처 개수: {df.shape[1]}")

# Part 2로 전달할 데이터 저장
df.to_pickle('ultra_model_part1_output.pkl')
installments.to_pickle('installments_temp.pkl')
credit_card.to_pickle('credit_card_temp.pkl')
pos_cash.to_pickle('pos_cash_temp.pkl')
print("✓ 중간 데이터 저장 완료")