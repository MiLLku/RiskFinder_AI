# ==============================================================================
# Home Credit Default Risk - ULTRA Model (Target: 0.8+ AUC)
# Part 2: Installments, Credit Card, POS CASH 피처 및 Target Encoding
# ==============================================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import gc

print("=" * 80)
print("🚀 ULTRA Model - Part 2: 추가 피처 엔지니어링")
print("=" * 80)

# Part 1 데이터 로드
print("\n[5/10] Part 1 데이터 로딩...")
df = pd.read_pickle('ultra_model_part1_output.pkl')
installments = pd.read_pickle('installments_temp.pkl')
credit_card = pd.read_pickle('credit_card_temp.pkl')
pos_cash = pd.read_pickle('pos_cash_temp.pkl')
print(f"✓ 데이터 로드 완료: {df.shape}")

# ==============================================================================
# 5. Installments 초고급 피처 (결제 행동 패턴)
# ==============================================================================
print("\n[6/10] Installments 초고급 피처...")

# 결제 차이 계산
installments['PAYMENT_DIFF'] = installments['DAYS_ENTRY_PAYMENT'] - installments['DAYS_INSTALMENT']
installments['AMT_PAYMENT_DIFF'] = installments['AMT_INSTALMENT'] - installments['AMT_PAYMENT']
installments['AMT_PAYMENT_RATIO'] = installments['AMT_PAYMENT'] / (installments['AMT_INSTALMENT'] + 1)

# 연체 및 과소지급 플래그
installments['IS_LATE'] = (installments['PAYMENT_DIFF'] > 0).astype(int)
installments['IS_VERY_LATE'] = (installments['PAYMENT_DIFF'] > 30).astype(int)
installments['IS_UNDERPAID'] = (installments['AMT_PAYMENT_DIFF'] > 0).astype(int)
installments['IS_OVERPAID'] = (installments['AMT_PAYMENT_DIFF'] < 0).astype(int)

# 연속 연체 계산
installments_sorted = installments.sort_values(['SK_ID_CURR', 'DAYS_INSTALMENT'])

def calc_max_late_streak(group):
    if len(group) == 0:
        return 0
    is_late = group['IS_LATE'].values
    max_streak = 0
    current_streak = 0
    for val in is_late:
        if val == 1:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0
    return max_streak

late_streak = installments_sorted.groupby('SK_ID_CURR').apply(calc_max_late_streak).reset_index(name='inst_max_late_streak')

# 기본 집계
installments_agg = installments.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'count',
    'NUM_INSTALMENT_VERSION': 'max',
    'NUM_INSTALMENT_NUMBER': 'max',
    'PAYMENT_DIFF': ['mean', 'max', 'min', 'std'],
    'AMT_PAYMENT_DIFF': ['mean', 'max', 'sum', 'std'],
    'AMT_PAYMENT_RATIO': ['mean', 'std', 'min', 'max'],
    'IS_LATE': ['sum', 'mean', 'max'],
    'IS_VERY_LATE': ['sum', 'mean'],
    'IS_UNDERPAID': ['sum', 'mean'],
    'IS_OVERPAID': ['sum', 'mean'],
    'AMT_INSTALMENT': ['sum', 'mean', 'max'],
    'AMT_PAYMENT': ['sum', 'mean', 'max']
}).reset_index()
installments_agg.columns = ['SK_ID_CURR'] + ['inst_' + '_'.join(col).strip('_') for col in installments_agg.columns[1:]]

# 최근 1년, 6개월, 3개월 패턴
for days in [365, 180, 90]:
    inst_recent = installments[installments['DAYS_INSTALMENT'] > -days]
    inst_recent_agg = inst_recent.groupby('SK_ID_CURR').agg({
        'PAYMENT_DIFF': ['mean', 'max'],
        'IS_LATE': ['sum', 'mean'],
        'AMT_PAYMENT_DIFF': 'sum'
    }).reset_index()
    inst_recent_agg.columns = ['SK_ID_CURR'] + [f'inst_{days}d_' + '_'.join(col).strip('_') for col in inst_recent_agg.columns[1:]]
    installments_agg = pd.merge(installments_agg, inst_recent_agg, on='SK_ID_CURR', how='left')

df = pd.merge(df, installments_agg, on='SK_ID_CURR', how='left')
df = pd.merge(df, late_streak, on='SK_ID_CURR', how='left')

print(f"✓ Installments 피처 추가: {df.shape}")
del installments, installments_agg, installments_sorted, late_streak
gc.collect()

# ==============================================================================
# 6. Credit Card 초고급 피처
# ==============================================================================
print("\n[7/10] Credit Card 초고급 피처...")

# 신용카드 잔액 비율
credit_card['BALANCE_RATIO'] = credit_card['AMT_BALANCE'] / (credit_card['AMT_CREDIT_LIMIT_ACTUAL'] + 1)
credit_card['DRAWINGS_RATIO'] = credit_card['AMT_DRAWINGS_ATM_CURRENT'] / (credit_card['AMT_CREDIT_LIMIT_ACTUAL'] + 1)
credit_card['PAYMENT_RATIO'] = credit_card['AMT_PAYMENT_CURRENT'] / (credit_card['AMT_INST_MIN_REGULARITY'] + 1)

# 최소 납부 대비 실제 납부
credit_card['PAYMENT_MIN_DIFF'] = credit_card['AMT_PAYMENT_CURRENT'] - credit_card['AMT_INST_MIN_REGULARITY']
credit_card['IS_UNDERPAID'] = (credit_card['PAYMENT_MIN_DIFF'] < 0).astype(int)

# 연체 및 한도 초과
credit_card['IS_DPD'] = (credit_card['SK_DPD'] > 0).astype(int)
credit_card['IS_DPD_DEF'] = (credit_card['SK_DPD_DEF'] > 0).astype(int)

# 기본 집계
cc_agg = credit_card.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'count',
    'MONTHS_BALANCE': ['min', 'max'],
    'AMT_BALANCE': ['mean', 'max', 'sum'],
    'AMT_CREDIT_LIMIT_ACTUAL': ['mean', 'max'],
    'AMT_DRAWINGS_ATM_CURRENT': ['mean', 'sum'],
    'AMT_DRAWINGS_CURRENT': ['mean', 'sum'],
    'AMT_DRAWINGS_POS_CURRENT': ['mean', 'sum'],
    'AMT_PAYMENT_CURRENT': ['mean', 'sum'],
    'AMT_PAYMENT_TOTAL_CURRENT': ['mean', 'sum'],
    'AMT_INST_MIN_REGULARITY': ['mean', 'sum'],
    'BALANCE_RATIO': ['mean', 'max', 'std'],
    'DRAWINGS_RATIO': ['mean', 'max'],
    'PAYMENT_RATIO': ['mean', 'std'],
    'IS_UNDERPAID': ['sum', 'mean'],
    'SK_DPD': ['mean', 'max', 'sum'],
    'SK_DPD_DEF': ['mean', 'max', 'sum'],
    'IS_DPD': 'sum',
    'IS_DPD_DEF': 'sum'
}).reset_index()
cc_agg.columns = ['SK_ID_CURR'] + ['cc_' + '_'.join(col).strip('_') for col in cc_agg.columns[1:]]

# 최근 6개월, 12개월 패턴
for months in [6, 12]:
    cc_recent = credit_card[credit_card['MONTHS_BALANCE'] >= -months]
    cc_recent_agg = cc_recent.groupby('SK_ID_CURR').agg({
        'AMT_BALANCE': 'mean',
        'BALANCE_RATIO': 'mean',
        'SK_DPD': ['mean', 'max'],
        'IS_DPD': 'sum'
    }).reset_index()
    cc_recent_agg.columns = ['SK_ID_CURR'] + [f'cc_{months}m_' + '_'.join(col).strip('_') for col in cc_recent_agg.columns[1:]]
    cc_agg = pd.merge(cc_agg, cc_recent_agg, on='SK_ID_CURR', how='left')

df = pd.merge(df, cc_agg, on='SK_ID_CURR', how='left')

print(f"✓ Credit Card 피처 추가: {df.shape}")
del credit_card, cc_agg
gc.collect()

# ==============================================================================
# 7. POS CASH 초고급 피처
# ==============================================================================
print("\n[8/10] POS CASH 초고급 피처...")

# POS 상태 더미
pos_cash['IS_COMPLETED'] = (pos_cash['NAME_CONTRACT_STATUS'] == 'Completed').astype(int)
pos_cash['IS_ACTIVE'] = (pos_cash['NAME_CONTRACT_STATUS'] == 'Active').astype(int)
pos_cash['IS_APPROVED'] = (pos_cash['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)

# 연체
pos_cash['IS_DPD'] = (pos_cash['SK_DPD'] > 0).astype(int)
pos_cash['IS_DPD_DEF'] = (pos_cash['SK_DPD_DEF'] > 0).astype(int)

# 기본 집계
pos_agg = pos_cash.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'count',
    'MONTHS_BALANCE': ['min', 'max', 'size'],
    'CNT_INSTALMENT': ['mean', 'max', 'sum'],
    'CNT_INSTALMENT_FUTURE': ['mean', 'sum'],
    'SK_DPD': ['mean', 'max', 'sum'],
    'SK_DPD_DEF': ['mean', 'max', 'sum'],
    'IS_COMPLETED': 'sum',
    'IS_ACTIVE': 'sum',
    'IS_APPROVED': 'sum',
    'IS_DPD': 'sum',
    'IS_DPD_DEF': 'sum'
}).reset_index()
pos_agg.columns = ['SK_ID_CURR'] + ['pos_' + '_'.join(col).strip('_') for col in pos_agg.columns[1:]]

# 최근 6개월, 12개월 패턴
for months in [6, 12]:
    pos_recent = pos_cash[pos_cash['MONTHS_BALANCE'] >= -months]
    pos_recent_agg = pos_recent.groupby('SK_ID_CURR').agg({
        'SK_DPD': ['mean', 'max'],
        'IS_DPD': 'sum',
        'IS_ACTIVE': 'sum'
    }).reset_index()
    pos_recent_agg.columns = ['SK_ID_CURR'] + [f'pos_{months}m_' + '_'.join(col).strip('_') for col in pos_recent_agg.columns[1:]]
    pos_agg = pd.merge(pos_agg, pos_recent_agg, on='SK_ID_CURR', how='left')

df = pd.merge(df, pos_agg, on='SK_ID_CURR', how='left')

print(f"✓ POS CASH 피처 추가: {df.shape}")
del pos_cash, pos_agg
gc.collect()

# ==============================================================================
# 8. 도메인 특화 고급 피처 (금융 리스크 지표)
# ==============================================================================
print("\n[9/10] 도메인 특화 금융 리스크 지표...")

# 전체 부채 부담률 (DTI - Debt to Income)
df['TOTAL_DEBT_BURDEN'] = (
    df['AMT_CREDIT'] + 
    df.get('bureau_AMT_CREDIT_SUM_DEBT_sum', 0) + 
    df.get('cc_AMT_BALANCE_sum', 0)
) / (df['AMT_INCOME_TOTAL'] + 1)

# 신용 이용률
df['CREDIT_UTILIZATION_SCORE'] = (
    df.get('bureau_AMT_CREDIT_SUM_DEBT_sum', 0) / 
    (df.get('bureau_AMT_CREDIT_SUM_LIMIT_sum', 0) + 1)
)

# 연체 위험 점수 (여러 소스의 연체 정보 결합)
df['DELINQUENCY_RISK_SCORE'] = (
    df.get('bureau_CREDIT_DAY_OVERDUE_sum', 0) * 0.3 +
    df.get('inst_IS_LATE_sum', 0) * 0.3 +
    df.get('cc_SK_DPD_sum', 0) * 0.2 +
    df.get('pos_SK_DPD_sum', 0) * 0.2
)

# 결제 안정성 점수
df['PAYMENT_STABILITY_SCORE'] = (
    df.get('inst_AMT_PAYMENT_RATIO_mean', 1) * 0.4 +
    df.get('cc_PAYMENT_RATIO_mean', 1) * 0.3 +
    (1 - df.get('inst_IS_LATE_mean', 0)) * 0.3
)

# 신용 다양성 점수
df['CREDIT_DIVERSITY_SCORE'] = (
    df.get('bureau_credit_type_count', 0) * 0.4 +
    df.get('prev_contract_type_div', 0) * 0.3 +
    df.get('prev_product_type_div', 0) * 0.3
)

# 최근 신용 활동 점수
df['RECENT_CREDIT_ACTIVITY'] = (
    df.get('prev_SK_ID_PREV_count', 0) * 0.3 +
    df.get('bureau_active_Active', 0) * 0.3 +
    df.get('pos_IS_ACTIVE_sum', 0) * 0.2 +
    df.get('cc_SK_ID_PREV_count', 0) * 0.2
)

# 재무 안정성 비율
df['FINANCIAL_STABILITY'] = (
    df['AMT_INCOME_TOTAL'] / (df['AMT_ANNUITY'] * 12 + 1)
)

# EXT_SOURCE와 다른 피처의 상호작용
df['EXT_CREDIT_INTERACTION'] = df['EXT_SOURCE_MEAN'] * df['CREDIT_INCOME_RATIO']
df['EXT_AGE_INTERACTION'] = df['EXT_SOURCE_MEAN'] * df['AGE']
df['EXT_EMPLOYED_INTERACTION'] = df['EXT_SOURCE_MEAN'] * df['YEARS_EMPLOYED']

# 나이 그룹별 위험도
df['AGE_RISK_GROUP'] = pd.cut(df['AGE'], bins=[0, 25, 35, 45, 55, 100], labels=[4, 3, 2, 1, 3], ordered=False)
df['AGE_RISK_GROUP'] = df['AGE_RISK_GROUP'].astype(float)

# 소득 그룹
df['INCOME_GROUP'] = pd.qcut(df['AMT_INCOME_TOTAL'], q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
df['INCOME_GROUP'] = df['INCOME_GROUP'].astype(float)

print(f"✓ 도메인 특화 피처 추가: {df.shape}")

# ==============================================================================
# 9. Target Encoding (교차검증 기반)
# ==============================================================================
print("\n[10/10] Target Encoding 적용...")

from sklearn.model_selection import KFold

# Target encoding할 카테고리 컬럼
cat_cols_for_target_encoding = [
    'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
    'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS',
    'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE', 'ORGANIZATION_TYPE'
]

# 타겟이 있는 데이터만 사용
df_with_target = df[df['TARGET'].notna()].copy()
X_for_encoding = df_with_target.drop(['TARGET', 'SK_ID_CURR'], axis=1)
y_for_encoding = df_with_target['TARGET']

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for col in cat_cols_for_target_encoding:
    if col in df.columns:
        print(f"  → Target encoding: {col}")
        
        # 전체 평균
        global_mean = y_for_encoding.mean()
        
        # 각 카테고리별 타겟 인코딩 값 저장
        target_encoded = np.zeros(len(df_with_target))
        
        for train_idx, val_idx in kf.split(X_for_encoding):
            X_train = df_with_target.iloc[train_idx]
            y_train = y_for_encoding.iloc[train_idx]
            X_val = df_with_target.iloc[val_idx]
            
            # 훈련 세트에서 카테고리별 평균 계산
            category_means = X_train.groupby(col)['TARGET'].mean()
            
            # 검증 세트에 매핑 (없는 카테고리는 전체 평균 사용)
            target_encoded[val_idx] = X_val[col].map(category_means).fillna(global_mean)
        
        # 전체 데이터셋에 적용
        category_means_full = df_with_target.groupby(col)['TARGET'].mean()
        df[f'{col}_TARGET_ENC'] = df[col].map(category_means_full).fillna(global_mean)

print(f"✓ Target Encoding 완료: {df.shape}")

print("\n✅ Part 2 완료! 다음 Part 3를 실행하세요.")
print(f"현재 피처 개수: {df.shape[1]}")

# Part 3로 전달할 데이터 저장
df.to_pickle('ultra_model_part2_output.pkl')
print("✓ 최종 데이터 저장 완료")