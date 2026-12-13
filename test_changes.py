import warnings
warnings.filterwarnings('ignore')
import sys
sys.path.insert(0, r'D:\celerates\Final Project Film Recomendation')

from utils import load_movies, predict_revenue, load_model, best_model_name, format_currency

# Test 1: load_movies() - genres_list berisi list nama genre
df = load_movies()
print('=== Test 1: load_movies() ===')
print(f'Total movies: {len(df)}')
print(f'Genre contoh dari baris pertama: {df["genres_list"][0]}')
print(f'Jumlah genre unik: {len(df["genres_list"].explode().unique())}')
# Check that genres_list contains proper genre names, not '['
sample_genres = df['genres_list'].explode().unique()
print(f'Sample genres: {sample_genres[:10]}')
has_bracket = any('[\"' in str(g) or '[]' in str(g) for g in sample_genres)
print(f'Contains bracket issues: {has_bracket}')

# Test 2: best_model_name()
print()
print('=== Test 2: best_model_name() ===')
print(f'Best model: {best_model_name()}')

# Test 3: predict_revenue for all 4 models
print()
print('=== Test 3: predict_revenue() ===')
payload = {
    'budget': 1000000,
    'runtime': 120,
    'popularity': 15.5,
    'vote_average': 7.5,
    'vote_count': 1000,
    'release_year': 2015,
    'main_genre': 'Drama'
}
for model_name in ['random_forest', 'gradient_boosting', 'xgboost', 'linear_regression']:
    try:
        pred = predict_revenue(payload, model_name)
        print(f'{model_name}: Rp {pred:,.0f}')
    except Exception as e:
        print(f'{model_name}: ERROR - {e}')

# Test 4: load_model
print()
print('=== Test 4: load_model() ===')
for model_name in ['random_forest', 'gradient_boosting', 'xgboost', 'linear_regression']:
    try:
        model = load_model(model_name)
        print(f'{model_name}: loaded successfully, type={type(model.named_steps["model"].__class__.__name__)}')
    except Exception as e:
        print(f'{model_name}: ERROR - {e}')

print()
print('=== All tests completed ===')
