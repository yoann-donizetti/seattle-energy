import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def eval_model(name, model, X_train, y_train, X_test, y_test, cv=5):
    """
    Évalue un modèle de machine learning avec validation croisée et métriques finales train/test.
    Effectue une évaluation complète du modèle comprenant :
    1. Validation croisée K-fold sur les données d'entraînement
    2. Entraînement final sur tout l'ensemble d'entraînement
    3. Prédictions sur les ensembles train et test
    4. Calcul de plusieurs métriques de performance
    Paramètres
    ----------
    name : str
        Nom du modèle pour l'affichage.
    model : estimateur scikit-learn
        Modèle de machine learning avec méthodes fit() et predict().
    X_train : array-like de forme (n_samples, n_features)
        Ensemble des variables explicatives d'entraînement.
    y_train : array-like de forme (n_samples,)
        Cible d'entraînement.
    X_test : array-like de forme (n_samples, n_features)
        Ensemble des variables explicatives de test.
    y_test : array-like de forme (n_samples,)
        Cible de test.
    cv : int, default=5
        Nombre de folds pour la validation croisée.
    Retourne
    -------
    dict
        Dictionnaire contenant :
        - name : str
        - cv_train_r2 : float - Moyenne des scores R² sur le train (validation croisée)
        - cv_test_r2 : float - Moyenne des scores R² sur la validation (validation croisée)
        - cv_test_mae : float - MAE moyen sur la validation (validation croisée)
        - cv_test_rmse : float - RMSE moyen sur la validation (validation croisée)
        - train_r2 : float - Score R² sur le train
        - test_r2 : float - Score R² sur le test
        - train_mae : float - MAE sur le train
        - test_mae : float - MAE sur le test
        - train_rmse : float - RMSE sur le train
        - test_rmse : float - RMSE sur le test
    """
    print(f"\n===== {name} =====")
    
    # 1) Validation croisée sur le TRAIN
    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error"
    }
    
    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )
    
    print(" Validation croisée :")
    print(f"  R2 train moyen : {cv_results['train_r2'].mean():.3f}")
    print(f"  R2 val   moyen : {cv_results['test_r2'].mean():.3f}")
    print(f"  MAE val        : {-cv_results['test_mae'].mean():.2f}")
    print(f"  RMSE val       : {-cv_results['test_rmse'].mean():.2f}")
    
    # 2) Entraînement final sur tout le TRAIN
    model.fit(X_train, y_train)
    
    # 3) Prédiction sur TRAIN et TEST
    y_train_pred = model.predict(X_train)
    y_test_pred  = model.predict(X_test)
    
    # 4) Métriques finales
    train_r2  = r2_score(y_train, y_train_pred)
    test_r2   = r2_score(y_test,  y_test_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae  = mean_absolute_error(y_test,  y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse  = np.sqrt(mean_squared_error(y_test,  y_test_pred))
    
    print("\n Évaluation finale (train/test) :")
    print(f"  R2 train : {train_r2:.3f} | test : {test_r2:.3f}")
    print(f"  MAE train: {train_mae:.2f} | test : {test_mae:.2f}")
    print(f"  RMSE train: {train_rmse:.2f} | test : {test_rmse:.2f}")
    return {
        "name": name,
        "cv_train_r2": cv_results['train_r2'].mean(),
        "cv_test_r2": cv_results['test_r2'].mean(),
        "cv_test_mae": -cv_results['test_mae'].mean(),
        "cv_test_rmse": -cv_results['test_rmse'].mean(),
        "train_r2": train_r2,
        "test_r2": test_r2,
        "train_mae": train_mae,
        "test_mae": test_mae,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse
    }

def clean_feature_name(name):
    """
    Nettoie et formate les noms de variables en supprimant les préfixes de pipeline et en rendant lisibles les variables catégorielles.
    Paramètres :
        name (str) : Nom de la variable, potentiellement préfixé (ex : 'num__', 'bool__', 'cat__') comme généré par un pipeline.
    Retourne :
        str : Nom nettoyé et lisible.
            - Pour les variables numériques ou booléennes, supprime le préfixe.
            - Pour les variables catégorielles encodées en one-hot, formate en 'colonne = modalité'.
            - Sinon, retourne le nom tel quel.
    Exemples :
        clean_feature_name('num__surface') -> 'surface'
        clean_feature_name('bool__is_new') -> 'is_new'
        clean_feature_name('cat__type_house') -> 'type = house'
        clean_feature_name('autre_variable') -> 'autre_variable'
    """
    # Variables numériques et booléennes
    if name.startswith("num__") or name.startswith("bool__"):
        return name.split("__", 1)[1]
    
    # Variables catégorielles OneHot
    if name.startswith("cat__"):
        # on enlève le préfixe "cat__"
        col_and_mod = name.split("__", 1)[1]
        # on sépare en "colonne" et "modalité"
        col, modality = col_and_mod.split("_", 1)
        return f"{col} = {modality}"
    
    # Sinon, on renvoie tel quel
    return name