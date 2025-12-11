# ==============================================================================
# Home Credit - Test Prediction & Submission
# ==============================================================================
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import joblib

print("=" * 80)
print("🔮 Test Data Prediction & Submission File Generation")
print("=" * 80)

# ==============================================================================
# 1. 모델 및 전처리기 로드
# ==============================================================================
print("\n[1/4] 저장된 모델 로딩...")
try:
    preprocessor = joblib.load('improved_preprocessor.pkl')
    xgb_model = joblib.load('improved_xgb_model.pkl')
    lgb_model = joblib.load('improved_lgb_model.pkl')
    print("  ✓ 모델 로드 완료!")
except FileNotFoundError as e:
    print(f"  ❌ Error: {e}")
    print("  먼저 improved_model.py를 실행하여 모델을 학습시켜주세요.")
    exit()

# ==============================================================================
# 2. 테스트 데이터 로드
# ==============================================================================
print("\n[2/4] 테스트 데이터 로딩...")
try:
    df_test = pd.read_csv('application_test.csv')
    print(f"  ✓ Test data: {df_test.shape}")
    
    prev_app = pd.read_csv('previous_application.csv')
    bureau = pd.read_csv('bureau.csv')
    bureau_balance = pd.read_csv('bureau_balance.csv')
    installments = pd.read_csv('installments_payments.csv')
    credit_card = pd.read_csv('credit_card_balance.csv')
    pos_cash = pd.read_csv('POS_CASH_balance.csv')
    
except FileNotFoundError as e:
    print(f"  ❌ Error: {e.filename} 파일을 찾을 수 없습니다.")
    exit()

# ==============================================================================
# 3. 피처 엔지니어링 (학습 데이터와 동일하게)
# ==============================================================================
print("\n[3/4] 피처 엔지니어링 적용...")

# 3-1. Previous Application
print("  → Previous Application...")
prev_agg = prev_app.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'count',
    'AMT_APPLICATION': ['mean', 'max', 'min'],
    'AMT_CREDIT': ['mean', 'max'],
    'AMT_ANNUITY': 'mean',
    'AMT_DOWN_PAYMENT': 'mean',
    'RATE_DOWN_PAYMENT': 'mean',
    'DAYS_DECISION': ['mean', 'min', 'max'],
    'CNT_PAYMENT': 'mean'
}).reset_index()
prev_agg.columns = ['SK_ID_CURR'] + ['prev_' + '_'.join(col).strip('_') for col in prev_agg.columns[1:]]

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

prev_app['CREDIT_TO_APPLICATION_RATIO'] = prev_app['AMT_CREDIT'] / (prev_app['AMT_APPLICATION'] + 1)
prev_ratio = prev_app.groupby('SK_ID_CURR')['CREDIT_TO_APPLICATION_RATIO'].agg(['mean', 'std']).reset_index()
prev_ratio.columns = ['SK_ID_CURR', 'prev_credit_app_ratio_mean', 'prev_credit_app_ratio_std']

prev_app_sorted = prev_app.sort_values('DAYS_DECISION')
prev_recent = prev_app_sorted.groupby('SK_ID_CURR').tail(3)
prev_recent_agg = prev_recent.groupby('SK_ID_CURR').agg({
    'AMT_APPLICATION': 'mean',
    'DAYS_DECISION': 'mean'
}).reset_index()
prev_recent_agg.columns = ['SK_ID_CURR', 'prev_recent_amt_app_mean', 'prev_recent_days_decision_mean']

df_test = pd.merge(df_test, prev_agg, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, prev_status_agg[['SK_ID_CURR', 'prev_approval_rate', 'prev_refusal_rate']], on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, prev_ratio, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, prev_recent_agg, on='SK_ID_CURR', how='left')

# 3-2. Bureau
print("  → Bureau...")
bureau_balance_status = pd.get_dummies(bureau_balance['STATUS'], prefix='bureau_bal_status')
bureau_balance_with_status = pd.concat([bureau_balance[['SK_ID_BUREAU', 'MONTHS_BALANCE']], bureau_balance_status], axis=1)
bureau_balance_agg = bureau_balance_with_status.groupby('SK_ID_BUREAU').agg({
    'MONTHS_BALANCE': 'count',
    **{col: 'sum' for col in bureau_balance_status.columns}
}).reset_index()
bureau_balance_agg.columns = ['SK_ID_BUREAU', 'bureau_bal_count'] + [col for col in bureau_balance_agg.columns[2:]]

bureau_balance_recent = bureau_balance[bureau_balance['MONTHS_BALANCE'] >= -6]
bureau_balance_recent_status = pd.get_dummies(bureau_balance_recent['STATUS'], prefix='bureau_bal_recent')
bureau_balance_recent_with_status = pd.concat([bureau_balance_recent[['SK_ID_BUREAU']], bureau_balance_recent_status], axis=1)
bureau_balance_recent_agg = bureau_balance_recent_with_status.groupby('SK_ID_BUREAU').sum().reset_index()

bureau = pd.merge(bureau, bureau_balance_agg, on='SK_ID_BUREAU', how='left')
bureau = pd.merge(bureau, bureau_balance_recent_agg, on='SK_ID_BUREAU', how='left')

bureau['OVERDUE_RATIO'] = bureau['AMT_CREDIT_SUM_OVERDUE'] / (bureau['AMT_CREDIT_SUM'] + 1)
bureau['DEBT_RATIO'] = bureau['AMT_CREDIT_SUM_DEBT'] / (bureau['AMT_CREDIT_SUM'] + 1)

bureau_diversity = bureau.groupby('SK_ID_CURR')['CREDIT_TYPE'].nunique().reset_index(name='bureau_credit_type_count')

bureau_agg = bureau.groupby('SK_ID_CURR').agg({
    'SK_ID_BUREAU': 'count',
    'DAYS_CREDIT': ['mean', 'min', 'max'],
    'CREDIT_DAY_OVERDUE': ['mean', 'max'],
    'DAYS_CREDIT_ENDDATE': ['mean', 'min'],
    'AMT_CREDIT_SUM': ['mean', 'sum'],
    'AMT_CREDIT_SUM_DEBT': ['mean', 'sum'],
    'AMT_CREDIT_SUM_OVERDUE': ['sum', 'max'],
    'OVERDUE_RATIO': ['mean', 'max'],
    'DEBT_RATIO': ['mean', 'max'],
    'bureau_bal_count': 'sum',
    'bureau_bal_status_0': 'sum',
    'bureau_bal_status_1': 'sum',
    'bureau_bal_status_2': 'sum',
    'bureau_bal_status_3': 'sum',
    'bureau_bal_status_4': 'sum',
    'bureau_bal_status_5': 'sum',
    'bureau_bal_status_C': 'sum',
    'bureau_bal_status_X': 'sum'
}).reset_index()
bureau_agg.columns = ['SK_ID_CURR'] + ['bureau_' + '_'.join(col).strip('_') for col in bureau_agg.columns[1:]]

bureau_active_dummies = pd.get_dummies(bureau['CREDIT_ACTIVE'], prefix='bureau_active')
bureau_with_active = pd.concat([bureau[['SK_ID_CURR']], bureau_active_dummies], axis=1)
bureau_active_agg = bureau_with_active.groupby('SK_ID_CURR').sum().reset_index()

df_test = pd.merge(df_test, bureau_agg, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, bureau_diversity, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, bureau_active_agg, on='SK_ID_CURR', how='left')

# 3-3. Installments
print("  → Installments...")
installments['PAYMENT_DIFF'] = installments['DAYS_ENTRY_PAYMENT'] - installments['DAYS_INSTALMENT']
installments['AMT_PAYMENT_DIFF'] = installments['AMT_INSTALMENT'] - installments['AMT_PAYMENT']
installments['IS_LATE'] = (installments['PAYMENT_DIFF'] > 0).astype(int)
installments['IS_UNDERPAID'] = (installments['AMT_PAYMENT_DIFF'] > 0).astype(int)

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

installments_agg = installments.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'count',
    'PAYMENT_DIFF': ['mean', 'max', 'min', 'std'],
    'AMT_PAYMENT_DIFF': ['mean', 'max', 'sum'],
    'IS_LATE': ['sum', 'mean'],
    'IS_UNDERPAID': ['sum', 'mean'],
    'AMT_INSTALMENT': 'sum',
    'AMT_PAYMENT': 'sum'
}).reset_index()
installments_agg.columns = ['SK_ID_CURR'] + ['inst_' + '_'.join(col).strip('_') for col in installments_agg.columns[1:]]

installments_recent = installments[installments['DAYS_INSTALMENT'] > -365]
installments_recent_agg = installments_recent.groupby('SK_ID_CURR').agg({
    'PAYMENT_DIFF': ['mean', 'max'],
    'IS_LATE': 'mean'
}).reset_index()
installments_recent_agg.columns = ['SK_ID_CURR', 'inst_recent_payment_diff_mean', 'inst_recent_payment_diff_max', 'inst_recent_late_rate']

df_test = pd.merge(df_test, installments_agg, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, late_streak, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, installments_recent_agg, on='SK_ID_CURR', how='left')

# 3-4. Credit Card
print("  → Credit Card...")
credit_card['CREDIT_UTILIZATION'] = credit_card['AMT_BALANCE'] / (credit_card['AMT_CREDIT_LIMIT_ACTUAL'] + 1e-6)
credit_card['ATM_DRAWING_RATIO'] = credit_card['AMT_DRAWINGS_ATM_CURRENT'] / (credit_card['AMT_DRAWINGS_CURRENT'] + 1e-6)
credit_card['POS_DRAWING_RATIO'] = credit_card['AMT_DRAWINGS_POS_CURRENT'] / (credit_card['AMT_DRAWINGS_CURRENT'] + 1e-6)

credit_card_agg = credit_card.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'nunique',
    'MONTHS_BALANCE': 'count',
    'AMT_BALANCE': ['mean', 'max', 'sum'],
    'AMT_CREDIT_LIMIT_ACTUAL': ['mean', 'max'],
    'AMT_DRAWINGS_ATM_CURRENT': ['sum', 'mean'],
    'AMT_DRAWINGS_CURRENT': ['sum', 'mean'],
    'AMT_DRAWINGS_POS_CURRENT': 'sum',
    'CNT_DRAWINGS_ATM_CURRENT': 'sum',
    'CNT_DRAWINGS_CURRENT': 'sum',
    'SK_DPD': ['mean', 'max', 'sum'],
    'SK_DPD_DEF': ['mean', 'max'],
    'CREDIT_UTILIZATION': ['mean', 'max', 'std'],
    'ATM_DRAWING_RATIO': 'mean',
    'POS_DRAWING_RATIO': 'mean'
}).reset_index()
credit_card_agg.columns = ['SK_ID_CURR'] + ['cc_' + '_'.join(col).strip('_') for col in credit_card_agg.columns[1:]]

credit_card_recent = credit_card[credit_card['MONTHS_BALANCE'] >= -12]
def calc_dpd_trend(group):
    if len(group) < 2:
        return 0
    x = group['MONTHS_BALANCE'].values
    y = group['SK_DPD'].values
    if len(x) > 1:
        return np.polyfit(x, y, 1)[0]
    return 0

cc_dpd_trend = credit_card_recent.groupby('SK_ID_CURR').apply(calc_dpd_trend).reset_index(name='cc_dpd_trend')

df_test = pd.merge(df_test, credit_card_agg, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, cc_dpd_trend, on='SK_ID_CURR', how='left')

# 3-5. POS CASH
print("  → POS CASH...")
pos_cash_agg = pos_cash.groupby('SK_ID_CURR').agg({
    'SK_ID_PREV': 'count',
    'MONTHS_BALANCE': 'count',
    'SK_DPD': ['mean', 'max', 'sum'],
    'SK_DPD_DEF': ['mean', 'max', 'sum']
}).reset_index()
pos_cash_agg.columns = ['SK_ID_CURR'] + ['pos_' + '_'.join(col).strip('_') for col in pos_cash_agg.columns[1:]]

pos_cash_recent = pos_cash[pos_cash['MONTHS_BALANCE'] > -12]
pos_cash_recent_agg = pos_cash_recent.groupby('SK_ID_CURR').agg({
    'SK_DPD': 'mean',
    'SK_DPD_DEF': 'mean'
}).reset_index()
pos_cash_recent_agg.columns = ['SK_ID_CURR', 'pos_recent_dpd_mean', 'pos_recent_dpd_def_mean']

df_test = pd.merge(df_test, pos_cash_agg, on='SK_ID_CURR', how='left')
df_test = pd.merge(df_test, pos_cash_recent_agg, on='SK_ID_CURR', how='left')

# 3-6. 결합 피처
print("  → 결합 피처...")
df_test['CREDIT_TO_INCOME_RATIO'] = df_test['AMT_CREDIT'] / (df_test['AMT_INCOME_TOTAL'] + 1e-6)
df_test['ANNUITY_TO_INCOME_RATIO'] = df_test['AMT_ANNUITY'] / (df_test['AMT_INCOME_TOTAL'] + 1e-6)
df_test['CREDIT_TO_GOODS_RATIO'] = df_test['AMT_CREDIT'] / (df_test['AMT_GOODS_PRICE'] + 1e-6)
df_test['ANNUITY_TO_CREDIT_RATIO'] = df_test['AMT_ANNUITY'] / (df_test['AMT_CREDIT'] + 1e-6)

df_test['AGE_YEARS'] = df_test['DAYS_BIRTH'] / -365
df_test['EMPLOYED_YEARS'] = df_test['DAYS_EMPLOYED'] / -365
df_test['EMPLOYED_TO_BIRTH_RATIO'] = df_test['DAYS_EMPLOYED'] / df_test['DAYS_BIRTH']

df_test['INCOME_PER_PERSON'] = df_test['AMT_INCOME_TOTAL'] / (df_test['CNT_FAM_MEMBERS'] + 1)
df_test['CHILDREN_RATIO'] = df_test['CNT_CHILDREN'] / (df_test['CNT_FAM_MEMBERS'] + 1)

document_cols = [col for col in df_test.columns if 'FLAG_DOCUMENT' in col]
df_test['DOCUMENT_COUNT'] = df_test[document_cols].sum(axis=1)

contact_cols = ['FLAG_MOBIL', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE', 'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL']
df_test['CONTACT_COUNT'] = df_test[contact_cols].sum(axis=1)

# 3-7. EXT_SOURCE 피처
print("  → EXT_SOURCE 피처...")
df_test['EXT_SOURCE_MEAN'] = df_test[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
df_test['EXT_SOURCE_STD'] = df_test[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].std(axis=1)
df_test['EXT_SOURCE_MAX'] = df_test[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].max(axis=1)
df_test['EXT_SOURCE_MIN'] = df_test[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].min(axis=1)
df_test['EXT_SOURCE_PROD'] = df_test['EXT_SOURCE_1'] * df_test['EXT_SOURCE_2'] * df_test['EXT_SOURCE_3']
df_test['EXT_SOURCE_WEIGHTED'] = (df_test['EXT_SOURCE_1'] * 0.25 + 
                                   df_test['EXT_SOURCE_2'] * 0.50 + 
                                   df_test['EXT_SOURCE_3'] * 0.25)

df_test['EXT2_CREDIT_RATIO'] = df_test['EXT_SOURCE_2'] * df_test['CREDIT_TO_INCOME_RATIO']
df_test['EXT2_ANNUITY_RATIO'] = df_test['EXT_SOURCE_2'] * df_test['ANNUITY_TO_INCOME_RATIO']
df_test['EXT2_AGE'] = df_test['EXT_SOURCE_2'] * df_test['AGE_YEARS']
df_test['EXT3_CREDIT_RATIO'] = df_test['EXT_SOURCE_3'] * df_test['CREDIT_TO_INCOME_RATIO']

df_test['EXT_SOURCE_1_MISSING'] = df_test['EXT_SOURCE_1'].isnull().astype(int)
df_test['EXT_SOURCE_2_MISSING'] = df_test['EXT_SOURCE_2'].isnull().astype(int)
df_test['EXT_SOURCE_3_MISSING'] = df_test['EXT_SOURCE_3'].isnull().astype(int)

# 3-8. 이상치 처리
df_test['DAYS_EMPLOYED'].replace(365243, np.nan, inplace=True)
df_test.loc[df_test['OWN_CAR_AGE'] > 100, 'OWN_CAR_AGE'] = np.nan
df_test.loc[df_test['AMT_INCOME_TOTAL'] > 1e8, 'AMT_INCOME_TOTAL'] = 1e8

print(f"  ✓ Feature engineering 완료: {df_test.shape}")

# ==============================================================================
# 4. 예측 및 제출 파일 생성
# ==============================================================================
print("\n[4/4] 예측 및 제출 파일 생성...")

# SK_ID_CURR 저장
test_ids = df_test['SK_ID_CURR'].copy()

# 피처 준비
X_test = df_test.drop(columns=['SK_ID_CURR'])

# 전처리
print("  → 전처리 적용 중...")
X_test_processed = preprocessor.transform(X_test)

# 예측
print("  → XGBoost 예측...")
xgb_pred = xgb_model.predict_proba(X_test_processed)[:, 1]

print("  → LightGBM 예측...")
lgb_pred = lgb_model.predict_proba(X_test_processed)[:, 1]

# 앙상블
print("  → 앙상블 예측...")
final_pred = 0.5 * xgb_pred + 0.5 * lgb_pred

# 제출 파일 생성
submission = pd.DataFrame({
    'SK_ID_CURR': test_ids,
    'TARGET': final_pred
})

submission.to_csv('submission_improved.csv', index=False)

print(f"\n  ✓ 제출 파일 생성 완료: submission_improved.csv")
print(f"  예측 샘플:")
print(submission.head(10))
print(f"\n  예측값 통계:")
print(submission['TARGET'].describe())

print("\n" + "=" * 80)
print("✅ 예측 완료!")
print("=" * 80)
print("\n📤 Kaggle에 제출하려면:")
print("  1. submission_improved.csv 파일을 다운로드")
print("  2. Kaggle Competition 페이지에서 'Submit Predictions' 클릭")
print("  3. 파일 업로드 및 제출")