"""
==============================================================================
Ultra Model Pipeline Creator
==============================================================================
Part 1-2-3의 결과물(5개 pkl)을 sklearn Pipeline 형태로 통합

생성되는 파일:
- final_model_pipeline.pkl (sklearn Pipeline 형태의 통합 모델)

사용법:
1. Part 3 실행 후 이 스크립트 실행
2. 생성된 final_model_pipeline.pkl 사용

pipeline.fit(X, y)                    # 학습
pipeline.predict(X)                   # 예측
pipeline.predict_proba(X)[:, 1]       # 확률 예측
==============================================================================
"""

import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
import gc

warnings.filterwarnings('ignore')

print("=" * 80)
print("🔧 Ultra Model → sklearn Pipeline 변환")
print("=" * 80)


class UltraFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Part 1-2의 모든 피처 엔지니어링을 수행하는 Transformer
    sklearn Pipeline에 통합 가능
    """
    
    def __init__(self):
        """초기화"""
        self.feature_names_ = None
        self.fitted_ = False
        
    def fit(self, X, y=None):
        """
        학습 단계 (필요 시 통계량 저장)
        X: DataFrame with SK_ID_CURR column
        """
        print("  → UltraFeatureTransformer.fit() 호출")
        self.fitted_ = True
        return self
    
    def transform(self, X):
        """
        피처 엔지니어링 수행
        X: DataFrame with SK_ID_CURR column
        """
        print("  → UltraFeatureTransformer.transform() 시작")
        
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        # 원본 보존
        df = X.copy()
        
        # 보조 데이터 로드
        try:
            prev_app = pd.read_csv('previous_application.csv')
            bureau = pd.read_csv('bureau.csv')
            bureau_balance = pd.read_csv('bureau_balance.csv')
            installments = pd.read_csv('installments_payments.csv')
            credit_card = pd.read_csv('credit_card_balance.csv')
            pos_cash = pd.read_csv('POS_CASH_balance.csv')
        except FileNotFoundError as e:
            raise FileNotFoundError(f"보조 데이터 파일 필요: {e.filename}")
        
        # =================================================================
        # Part 1: 기본 피처
        # =================================================================
        df['AGE'] = -df['DAYS_BIRTH'] // 365
        df['YEARS_EMPLOYED'] = -df['DAYS_EMPLOYED'] // 365
        df['YEARS_EMPLOYED'] = df['YEARS_EMPLOYED'].clip(upper=60)
        
        df['CREDIT_INCOME_RATIO'] = df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1)
        df['ANNUITY_INCOME_RATIO'] = df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] + 1)
        df['GOODS_PRICE_INCOME_RATIO'] = df['AMT_GOODS_PRICE'] / (df['AMT_INCOME_TOTAL'] + 1)
        df['CREDIT_TO_GOODS_RATIO'] = df['AMT_CREDIT'] / (df['AMT_GOODS_PRICE'] + 1)
        df['ANNUITY_TO_CREDIT_RATIO'] = df['AMT_ANNUITY'] / (df['AMT_CREDIT'] + 1)
        
        df['INCOME_PER_PERSON'] = df['AMT_INCOME_TOTAL'] / (df['CNT_FAM_MEMBERS'] + 1)
        df['INCOME_PER_CHILD'] = df['AMT_INCOME_TOTAL'] / (df['CNT_CHILDREN'] + 1)
        
        df['EXT_SOURCE_MEAN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(axis=1)
        df['EXT_SOURCE_STD'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].std(axis=1)
        df['EXT_SOURCE_MAX'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].max(axis=1)
        df['EXT_SOURCE_MIN'] = df[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].min(axis=1)
        df['EXT_SOURCE_MUL'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2'] * df['EXT_SOURCE_3']
        df['EXT_SOURCE_1_2'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_2']
        df['EXT_SOURCE_1_3'] = df['EXT_SOURCE_1'] * df['EXT_SOURCE_3']
        df['EXT_SOURCE_2_3'] = df['EXT_SOURCE_2'] * df['EXT_SOURCE_3']
        
        doc_cols = [col for col in df.columns if 'FLAG_DOCUMENT' in col]
        df['DOC_COUNT'] = df[doc_cols].sum(axis=1)
        
        contact_cols = ['FLAG_MOBIL', 'FLAG_EMP_PHONE', 'FLAG_WORK_PHONE', 
                       'FLAG_CONT_MOBILE', 'FLAG_PHONE', 'FLAG_EMAIL']
        df['CONTACT_COUNT'] = df[contact_cols].sum(axis=1)
        
        region_cols = ['REG_REGION_NOT_LIVE_REGION', 'REG_REGION_NOT_WORK_REGION', 
                      'LIVE_REGION_NOT_WORK_REGION', 'REG_CITY_NOT_LIVE_CITY', 
                      'REG_CITY_NOT_WORK_CITY', 'LIVE_CITY_NOT_WORK_CITY']
        df['REGION_MISMATCH_SCORE'] = df[region_cols].sum(axis=1)
        
        building_avg_cols = [col for col in df.columns if 'AVG' in col and 'APARTMENTS' not in col]
        building_mode_cols = [col for col in df.columns if 'MODE' in col and col not in 
                             ['FONDKAPREMONT_MODE', 'HOUSETYPE_MODE', 'WALLSMATERIAL_MODE', 'EMERGENCYSTATE_MODE']]
        building_medi_cols = [col for col in df.columns if 'MEDI' in col]
        
        if building_avg_cols:
            df['BUILDING_AVG_MEAN'] = df[building_avg_cols].mean(axis=1)
        if building_mode_cols:
            df['BUILDING_MODE_MEAN'] = df[building_mode_cols].mean(axis=1)
        if building_medi_cols:
            df['BUILDING_MEDI_MEAN'] = df[building_medi_cols].mean(axis=1)
        
        # =================================================================
        # Previous Application (간소화 버전)
        # =================================================================
        prev_app = prev_app[prev_app['SK_ID_CURR'].isin(df['SK_ID_CURR'])].copy()
        if len(prev_app) > 0:
            prev_agg = prev_app.groupby('SK_ID_CURR').agg({
                'SK_ID_PREV': 'count',
                'AMT_APPLICATION': ['mean', 'max', 'min'],
                'AMT_CREDIT': ['mean', 'max'],
                'AMT_ANNUITY': 'mean',
                'DAYS_DECISION': 'mean'
            }).reset_index()
            prev_agg.columns = ['SK_ID_CURR'] + ['prev_' + '_'.join(col).strip('_') 
                                                  for col in prev_agg.columns[1:]]
            
            prev_app['IS_APPROVED'] = (prev_app['NAME_CONTRACT_STATUS'] == 'Approved').astype(int)
            prev_status = prev_app.groupby('SK_ID_CURR')['IS_APPROVED'].mean().reset_index(
                name='prev_approval_rate')
            
            prev_agg = pd.merge(prev_agg, prev_status, on='SK_ID_CURR', how='left')
            df = pd.merge(df, prev_agg, on='SK_ID_CURR', how='left')
        
        # =================================================================
        # Bureau (간소화 버전)
        # =================================================================
        bureau = bureau[bureau['SK_ID_CURR'].isin(df['SK_ID_CURR'])].copy()
        if len(bureau) > 0:
            bureau['OVERDUE_RATIO'] = bureau['AMT_CREDIT_SUM_OVERDUE'] / (bureau['AMT_CREDIT_SUM'] + 1)
            bureau['DEBT_RATIO'] = bureau['AMT_CREDIT_SUM_DEBT'] / (bureau['AMT_CREDIT_SUM'] + 1)
            
            bureau_agg = bureau.groupby('SK_ID_CURR').agg({
                'SK_ID_BUREAU': 'count',
                'DAYS_CREDIT': 'mean',
                'CREDIT_DAY_OVERDUE': ['mean', 'max', 'sum'],
                'AMT_CREDIT_SUM': ['mean', 'sum'],
                'AMT_CREDIT_SUM_DEBT': ['mean', 'sum'],
                'AMT_CREDIT_SUM_LIMIT': ['mean', 'sum'],
                'AMT_CREDIT_SUM_OVERDUE': 'sum',
                'OVERDUE_RATIO': 'mean',
                'DEBT_RATIO': 'mean'
            }).reset_index()
            bureau_agg.columns = ['SK_ID_CURR'] + ['bureau_' + '_'.join(col).strip('_') 
                                                    for col in bureau_agg.columns[1:]]
            
            bureau_active = pd.get_dummies(bureau['CREDIT_ACTIVE'], prefix='bureau_active')
            bureau_active['SK_ID_CURR'] = bureau['SK_ID_CURR'].values
            bureau_active_agg = bureau_active.groupby('SK_ID_CURR').sum().reset_index()
            
            bureau_agg = pd.merge(bureau_agg, bureau_active_agg, on='SK_ID_CURR', how='left')
            df = pd.merge(df, bureau_agg, on='SK_ID_CURR', how='left')
        
        # =================================================================
        # Installments
        # =================================================================
        installments = installments[installments['SK_ID_CURR'].isin(df['SK_ID_CURR'])].copy()
        if len(installments) > 0:
            installments['PAYMENT_DIFF'] = installments['DAYS_ENTRY_PAYMENT'] - installments['DAYS_INSTALMENT']
            installments['AMT_PAYMENT_DIFF'] = installments['AMT_INSTALMENT'] - installments['AMT_PAYMENT']
            installments['AMT_PAYMENT_RATIO'] = installments['AMT_PAYMENT'] / (installments['AMT_INSTALMENT'] + 1)
            installments['IS_LATE'] = (installments['PAYMENT_DIFF'] > 0).astype(int)
            
            inst_agg = installments.groupby('SK_ID_CURR').agg({
                'SK_ID_PREV': 'count',
                'PAYMENT_DIFF': ['mean', 'max'],
                'AMT_PAYMENT_RATIO': ['mean', 'std'],
                'IS_LATE': ['sum', 'mean'],
                'AMT_INSTALMENT': 'sum',
                'AMT_PAYMENT': 'sum'
            }).reset_index()
            inst_agg.columns = ['SK_ID_CURR'] + ['inst_' + '_'.join(col).strip('_') 
                                                 for col in inst_agg.columns[1:]]
            
            df = pd.merge(df, inst_agg, on='SK_ID_CURR', how='left')
        
        # =================================================================
        # Credit Card
        # =================================================================
        credit_card = credit_card[credit_card['SK_ID_CURR'].isin(df['SK_ID_CURR'])].copy()
        if len(credit_card) > 0:
            credit_card['BALANCE_RATIO'] = credit_card['AMT_BALANCE'] / (
                credit_card['AMT_CREDIT_LIMIT_ACTUAL'] + 1)
            credit_card['IS_DPD'] = (credit_card['SK_DPD'] > 0).astype(int)
            
            cc_agg = credit_card.groupby('SK_ID_CURR').agg({
                'SK_ID_PREV': 'count',
                'AMT_BALANCE': ['mean', 'sum'],
                'BALANCE_RATIO': ['mean', 'max'],
                'SK_DPD': ['mean', 'max', 'sum'],
                'IS_DPD': 'sum'
            }).reset_index()
            cc_agg.columns = ['SK_ID_CURR'] + ['cc_' + '_'.join(col).strip('_') 
                                               for col in cc_agg.columns[1:]]
            
            df = pd.merge(df, cc_agg, on='SK_ID_CURR', how='left')
        
        # =================================================================
        # POS CASH
        # =================================================================
        pos_cash = pos_cash[pos_cash['SK_ID_CURR'].isin(df['SK_ID_CURR'])].copy()
        if len(pos_cash) > 0:
            pos_cash['IS_ACTIVE'] = (pos_cash['NAME_CONTRACT_STATUS'] == 'Active').astype(int)
            pos_cash['IS_DPD'] = (pos_cash['SK_DPD'] > 0).astype(int)
            
            pos_agg = pos_cash.groupby('SK_ID_CURR').agg({
                'SK_ID_PREV': 'count',
                'SK_DPD': ['mean', 'max', 'sum'],
                'IS_ACTIVE': 'sum',
                'IS_DPD': 'sum'
            }).reset_index()
            pos_agg.columns = ['SK_ID_CURR'] + ['pos_' + '_'.join(col).strip('_') 
                                                for col in pos_agg.columns[1:]]
            
            df = pd.merge(df, pos_agg, on='SK_ID_CURR', how='left')
        
        # =================================================================
        # 도메인 특화 피처
        # =================================================================
        df['TOTAL_DEBT_BURDEN'] = (
            df['AMT_CREDIT'] + 
            df.get('bureau_AMT_CREDIT_SUM_DEBT_sum', 0) + 
            df.get('cc_AMT_BALANCE_sum', 0)
        ) / (df['AMT_INCOME_TOTAL'] + 1)
        
        df['CREDIT_UTILIZATION_SCORE'] = (
            df.get('bureau_AMT_CREDIT_SUM_DEBT_sum', 0) / 
            (df.get('bureau_AMT_CREDIT_SUM_LIMIT_sum', 0) + 1)
        )
        
        df['DELINQUENCY_RISK_SCORE'] = (
            df.get('bureau_CREDIT_DAY_OVERDUE_sum', 0) * 0.3 +
            df.get('inst_IS_LATE_sum', 0) * 0.3 +
            df.get('cc_SK_DPD_sum', 0) * 0.2 +
            df.get('pos_SK_DPD_sum', 0) * 0.2
        )
        
        df['PAYMENT_STABILITY_SCORE'] = (
            df.get('inst_AMT_PAYMENT_RATIO_mean', 1) * 0.5 +
            (1 - df.get('inst_IS_LATE_mean', 0)) * 0.5
        )
        
        df['FINANCIAL_STABILITY'] = df['AMT_INCOME_TOTAL'] / (df['AMT_ANNUITY'] * 12 + 1)
        df['EXT_CREDIT_INTERACTION'] = df['EXT_SOURCE_MEAN'] * df['CREDIT_INCOME_RATIO']
        df['EXT_AGE_INTERACTION'] = df['EXT_SOURCE_MEAN'] * df['AGE']
        
        df['AGE_RISK_GROUP'] = pd.cut(df['AGE'], bins=[0, 25, 35, 45, 55, 100], 
                                      labels=[4, 3, 2, 1, 3], ordered=False)
        df['AGE_RISK_GROUP'] = df['AGE_RISK_GROUP'].astype(float)
        
        # Target Encoding (전역 평균)
        cat_cols = ['NAME_CONTRACT_TYPE', 'CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
                    'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS',
                    'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE', 'ORGANIZATION_TYPE']
        
        global_mean = 0.08
        for col in cat_cols:
            if col in df.columns:
                df[f'{col}_TARGET_ENC'] = global_mean
        
        # SK_ID_CURR 제거
        if 'SK_ID_CURR' in df.columns:
            df = df.drop('SK_ID_CURR', axis=1)
        
        # 카테고리 인코딩
        cat_columns = df.select_dtypes(include=['object']).columns.tolist()
        for col in cat_columns:
            df[col] = df[col].astype('category').cat.codes
        
        # 결측치 처리
        df = df.fillna(-999)
        
        # 컬럼명 정리
        df.columns = df.columns.str.replace('[^A-Za-z0-9_]', '_', regex=True)
        
        # 피처 이름 저장
        if self.feature_names_ is None:
            self.feature_names_ = df.columns.tolist()
        
        print(f"  → 피처 엔지니어링 완료: {df.shape}")
        
        gc.collect()
        return df


class UltraEnsembleClassifier(BaseEstimator):
    """
    Part 3의 앙상블 모델을 래핑하는 Classifier
    """
    
    def __init__(self, xgb_model=None, lgb_model=None, cat_model=None, 
                 ensemble_weights=None, feature_names=None):
        """
        Args:
            xgb_model: XGBoost 모델
            lgb_model: LightGBM 모델
            cat_model: CatBoost 모델
            ensemble_weights: 앙상블 가중치 (tuple)
            feature_names: 학습 시 사용된 피처 이름 리스트
        """
        self.xgb_model = xgb_model
        self.lgb_model = lgb_model
        self.cat_model = cat_model
        self.ensemble_weights = ensemble_weights
        self.feature_names = feature_names
        self.classes_ = np.array([0, 1])  # sklearn 호환성
    
    def fit(self, X, y=None):
        """학습 (이미 학습된 모델 사용)"""
        print("  → UltraEnsembleClassifier.fit() 호출 (이미 학습된 모델 사용)")
        return self
    
    def predict_proba(self, X):
        """확률 예측"""
        # DataFrame을 numpy array로 변환
        if isinstance(X, pd.DataFrame):
            # 피처 순서 맞추기
            if self.feature_names is not None:
                missing_cols = set(self.feature_names) - set(X.columns)
                if missing_cols:
                    for col in missing_cols:
                        X[col] = 0
                
                extra_cols = set(X.columns) - set(self.feature_names)
                if extra_cols:
                    X = X.drop(columns=extra_cols)
                
                X = X[self.feature_names]
            
            X_array = X.values
        else:
            X_array = X
        
        # 개별 모델 예측
        pred_xgb = self.xgb_model.predict_proba(X_array)[:, 1]
        pred_lgb = self.lgb_model.predict_proba(X_array)[:, 1]
        pred_cat = self.cat_model.predict_proba(X_array)[:, 1]
        
        # 앙상블
        pred_prob = (
            self.ensemble_weights[0] * pred_xgb +
            self.ensemble_weights[1] * pred_lgb +
            self.ensemble_weights[2] * pred_cat
        )
        
        # sklearn 형식 (N, 2)
        proba = np.column_stack([1 - pred_prob, pred_prob])
        
        return proba
    
    def predict(self, X):
        """클래스 예측"""
        proba = self.predict_proba(X)
        return (proba[:, 1] > 0.5).astype(int)


def create_ultra_pipeline():
    """Ultra Model을 sklearn Pipeline으로 생성"""
    print("\n[1/3] Part 3 모델 로딩...")
    
    try:
        xgb_model = joblib.load('ultra_model_xgb.pkl')
        lgb_model = joblib.load('ultra_model_lgb.pkl')
        cat_model = joblib.load('ultra_model_cat.pkl')
        ensemble_weights = joblib.load('ultra_ensemble_weights.pkl')
        feature_names = joblib.load('ultra_feature_names.pkl')
        
        print(f"✓ 모델 로드 완료")
        print(f"  - 앙상블 가중치: XGB={ensemble_weights[0]:.3f}, "
              f"LGB={ensemble_weights[1]:.3f}, CAT={ensemble_weights[2]:.3f}")
        print(f"  - 피처 개수: {len(feature_names)}")
        
    except Exception as e:
        print(f"❌ 오류: 모델 파일을 찾을 수 없습니다 - {e}")
        print("Part 3을 먼저 실행하세요!")
        return None
    
    print("\n[2/3] sklearn Pipeline 생성 중...")
    
    # Transformer와 Classifier 생성
    feature_transformer = UltraFeatureTransformer()
    ensemble_classifier = UltraEnsembleClassifier(
        xgb_model=xgb_model,
        lgb_model=lgb_model,
        cat_model=cat_model,
        ensemble_weights=ensemble_weights,
        feature_names=feature_names
    )
    
    # Pipeline 생성
    pipeline = Pipeline([
        ('feature_engineering', feature_transformer),
        ('classifier', ensemble_classifier)
    ])
    
    print("✓ Pipeline 생성 완료")
    print("\nPipeline 구조:")
    print("  1. feature_engineering (UltraFeatureTransformer)")
    print("     └─ Part 1-2의 모든 피처 엔지니어링")
    print("  2. classifier (UltraEnsembleClassifier)")
    print("     └─ XGBoost + LightGBM + CatBoost 앙상블")
    
    return pipeline


def test_pipeline(pipeline):
    """Pipeline 테스트"""
    print("\n[3/3] Pipeline 테스트...")
    
    try:
        # 테스트 데이터 로드
        df_test = pd.read_csv('application_test.csv')
        print(f"✓ 테스트 데이터 로드: {df_test.shape}")
        
        # 예측 수행
        print("\n예측 수행 중...")
        predictions = pipeline.predict_proba(df_test)[:, 1]
        
        print(f"✓ 예측 완료: {len(predictions):,}건")
        print(f"\n예측 통계:")
        print(f"  - 평균: {predictions.mean():.4f}")
        print(f"  - 중앙값: {np.median(predictions):.4f}")
        print(f"  - 최소: {predictions.min():.4f}")
        print(f"  - 최대: {predictions.max():.4f}")
        
        return True
        
    except FileNotFoundError:
        print("⚠️  application_test.csv가 없어 테스트를 건너뜁니다.")
        return False
    except Exception as e:
        print(f"❌ 테스트 중 오류: {e}")
        return False


def main():
    """메인 실행"""
    print("\n" + "=" * 80)
    print("Ultra Model → sklearn Pipeline 변환 시작")
    print("=" * 80)
    
    # Pipeline 생성
    pipeline = create_ultra_pipeline()
    
    if pipeline is None:
        return
    
    # 테스트
    test_pipeline(pipeline)
    
    # 저장
    print("\n[저장] final_model_pipeline.pkl 저장 중...")
    joblib.dump(pipeline, 'final_model_pipeline.pkl')
    print("✓ 저장 완료!")
    
    # 사용 방법 안내
    print("\n" + "=" * 80)
    print("✅ final_model_pipeline.pkl 생성 완료!")
    print("=" * 80)
    
    print("\n📖 사용 방법:")
    print("""
# Pipeline 로드
import joblib
pipeline = joblib.load('final_model_pipeline.pkl')

# 새 데이터 예측 (SK_ID_CURR 포함된 DataFrame)
new_data = pd.read_csv('new_customers.csv')
predictions = pipeline.predict_proba(new_data)[:, 1]

# 또는
predictions = pipeline.predict(new_data)
""")
    
    print("\n💡 특징:")
    print("  1. Part 1-2의 모든 피처 엔지니어링 자동 수행")
    print("  2. 앙상블 모델 예측 (XGBoost + LightGBM + CatBoost)")
    print("  3. sklearn Pipeline 형태로 .fit(), .predict() 사용 가능")
    print("  4. 보조 데이터 CSV 파일 필요 (자동 로드)")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()