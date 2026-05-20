import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Afficher les dimensions d'un data frame
def fct_dimension_df(df: pd.DataFrame, nom=None) -> None:
    """
    Affiche les dimensions d'un DataFrame, avec option pour afficher son nom.

    Parametres
    ----------
    pd.DataFrame
        Le DataFrame à traiter
    nom
        Le nom de la Table (facultatif)
    """
    n_lignes, n_colonnes = df.shape
    
    if nom is not None:
        print(f"Nom du DataFrame    : {nom}")
        print(f"Nombre de lignes    : {n_lignes}")
        print(f"Nombre de colonnes  : {n_colonnes}")



# Suppression des doublons d'un data frame
def fct_vider_doublon_df(df: pd.DataFrame, inplace: bool = True) -> pd.DataFrame:
    """
    Supprime les doublons d'un DataFrame et informe l'utilisateur.
    
    Parameters
    ----------
    df : pd.DataFrame
        Le DataFrame à traiter.
    inplace : bool, optional (default=True)
        Si True, modifie directement le DataFrame fourni.
        Si False, retourne une copie sans doublons.
    
    Returns
    -------
    pd.DataFrame
        Le DataFrame sans doublons.
    """
    nb_doublons = df.duplicated().sum()

    if nb_doublons > 0:
        print(f"\nIl y a {nb_doublons} doublon(s).\n")
    else:
        print("\nIl n'y a pas de doublons.\n")

    if inplace:
        df.drop_duplicates(inplace=True)
        return df
    else:
        return df.drop_duplicates()
    

# Supression colonnes vides
def fct_suppression_col_vide(df: pd.DataFrame, seuil: float = 100, inplace: bool = True) -> pd.DataFrame:
    """
    Supprime les colonnes d'un DataFrame dont le pourcentage de valeurs manquantes
    est supérieur ou égal au seuil choisi. Affiche un diagnostic par tranches de 20 %.
    
    Parameters
    ----------
    df : pd.DataFrame
        Le DataFrame à analyser.
    seuil : float, optional (default=100)
        Pourcentage de valeurs manquantes à partir duquel une colonne est supprimée.
    inplace : bool, optional (default=True)
        Si True, modifie directement le DataFrame fourni.
        Si False, retourne une copie sans les colonnes supprimées.
    
    Returns
    -------
    pd.DataFrame
        Le DataFrame sans les colonnes supprimées.
    """
    if len(df) == 0:
        print("\nLe DataFrame est vide, aucune analyse possible.\n")
        return df.copy() if not inplace else df
    
    # Calcul du pourcentage de valeurs manquantes par colonne
    tx_vide = (df.isnull().sum() / len(df) * 100).round(2)
    
    # Définition des tranches de 20 %
    bins = list(range(0, 121, 20))
    categories = pd.cut(tx_vide, bins=bins, right=False)
    
    print("\nRépartition des colonnes par tranches de 20% de valeurs manquantes :")
    for interval in categories.cat.categories:
        cols_in_range = tx_vide[categories == interval].index.tolist()
        if cols_in_range:
            print(f"{interval}: {len(cols_in_range)} colonnes")
            print(" ->", ", ".join(cols_in_range))
    
    # Colonnes à supprimer
    col_a_sup = tx_vide[tx_vide >= seuil].index
    
    if len(col_a_sup) > 0:
        print(f"\nNombre de colonnes à supprimer : {len(col_a_sup)}")
        print("Colonnes concernées :")
        print(tx_vide[col_a_sup], "\n")
        if inplace:
            df.drop(columns=col_a_sup, inplace=True)
            return df
        else:
            return df.drop(columns=col_a_sup)
    else:
        print("\nAucune colonne à supprimer selon le seuil choisi.")
        return df.copy() if not inplace else df
    


def fct_df_analyse_object_columns(df, top_n=5, show_top=True, show_plot=True, show_fill_plot=True):
    """
    Analyse les colonnes de type object dans un DataFrame.
    
    Retourne un tableau récapitulatif avec :
    - nb de valeurs uniques
    - valeur la plus fréquente
    - occurrences
    - pourcentage de la valeur la plus fréquente
    - taux de remplissage de la colonne
    
    Paramètres
    ----------
    df : pandas.DataFrame
        Le DataFrame à analyser.
    top_n : int, optionnel (default=5)
        Nombre de modalités les plus fréquentes à afficher par colonne.
    show_top : bool, optionnel (default=True)
        Si True, affiche le top_n des modalités par colonne.
    show_plot : bool, optionnel (default=True)
        Si True, affiche un barplot du nombre de valeurs uniques par colonne.
    show_fill_plot : bool, optionnel (default=True)
        Si True, affiche un barplot du taux de remplissage par colonne.
    """
    if len(df) == 0:
        print("⚠️ Le DataFrame est vide, aucune analyse possible.")
        return pd.DataFrame()

    object_cols = df.select_dtypes(include=['object']).columns.tolist()
    summary_list = []

    for c in object_cols:
        counts = df[c].value_counts()

        if counts.empty:
            top_value, top_count, top_percent = None, 0, 0
        else:
            top_value = counts.index[0]
            top_count = counts.iloc[0]
            top_percent = (top_count / len(df)) * 100

        # taux de remplissage
        tx_remplissage = (df[c].notna().sum() / len(df)) * 100
        nb_na=df[c].isna().sum()

        summary_list.append({
            "colonne": c,
            "nb_valeurs_uniques": df[c].nunique(),
            "valeur_plus_frequente": top_value,
            "occurrences": top_count,
            "pourcentage": round(top_percent, 2),
            "tx_remplissage": round(tx_remplissage, 2),
            "nb_na" : nb_na
        })

        # affichage conditionnel du top_n
        if show_top:
            print(f"\nTop {top_n} valeurs pour '{c}':")
            summary = pd.DataFrame({
                "count": counts.head(top_n),
                "percent": (counts.head(top_n) / len(df) * 100).round(2)
            })
            print(summary)

    summary_df = pd.DataFrame(summary_list)

    # Graphique du nombre de valeurs uniques
    if show_plot and not summary_df.empty:
        unique_counts = df[object_cols].nunique().sort_values(ascending=False)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=unique_counts.index, y=unique_counts.values)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Nombre de valeurs uniques")
        plt.title("Nombre de valeurs uniques par colonne object")
        plt.tight_layout()
        plt.show()

    # Graphique du taux de remplissage
    if show_fill_plot and not summary_df.empty:
        fill_rates = (df[object_cols].notna().sum() / len(df) * 100).sort_values(ascending=False)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=fill_rates.index, y=fill_rates.values)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Taux de remplissage (%)")
        plt.title("Taux de remplissage par colonne object")
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.show()

    return summary_df




def fct_df_analyse_numeric_columns(df, show_boxplot=True, show_histplot=True):
    """
    Analyse les colonnes numériques d'un DataFrame.
    
    Retourne un tableau récapitulatif avec :
    - nb de valeurs uniques
    - min, max
    - moyenne, médiane, écart-type
    - taux de remplissage (%)
    - nb de NaN
    - type exact de la colonne
    
    Paramètres
    ----------
    df : pandas.DataFrame
        Le DataFrame à analyser.
    show_boxplot : bool, optionnel (default=True)
        Si True, affiche un boxplot individuel pour chaque colonne numérique.
    show_histplot : bool, optionnel (default=True)
        Si True, affiche un histogramme (histplot) individuel pour chaque colonne numérique.
    """
    if len(df) == 0:
        print("⚠️ Le DataFrame est vide, aucune analyse possible.")
        return pd.DataFrame()

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    summary_list = []

    for c in numeric_cols:
        col = df[c].dropna()
        nb_na = df[c].isna().sum()
        tx_remplissage = (df[c].notna().sum() / len(df)) * 100

        summary_list.append({
            "colonne": c,
            "type_exact": str(df[c].dtype),
            "nb_valeurs_uniques": df[c].nunique(),
            "min": col.min() if not col.empty else None,
            "max": col.max() if not col.empty else None,
            "moyenne": round(col.mean(), 2) if not col.empty else None,
            "mediane": round(col.median(), 2) if not col.empty else None,
            "ecart_type": round(col.std(), 2) if not col.empty else None,
            "tx_remplissage": round(tx_remplissage, 2),
            "nb_na": nb_na
        })

        # Affichage conditionnel des boxplots
        if show_boxplot and not col.empty:
            plt.figure(figsize=(6, 4))
            sns.boxplot(y=col, color="skyblue")
            plt.title(f"Boxplot de la colonne '{c}'")
            plt.ylabel(c)
            plt.tight_layout()
            plt.show()

        # Affichage conditionnel des histplots
        if show_histplot and not col.empty:
            plt.figure(figsize=(6, 4))
            sns.histplot(col, bins=50, kde=True, color="salmon")
            plt.title(f"Histogramme de la colonne '{c}'")
            plt.xlabel(c)
            plt.ylabel("Fréquence")
            plt.tight_layout()
            plt.show()

    summary_df = pd.DataFrame(summary_list)
    return summary_df



def fct_analyse_object_column(col):
    """
    Analyse simple d'une colonne object :
    - Distribution des valeurs
    - Value counts en %
    - Tri décroissant
    """

    if col.empty:
        print("Colonne vide")
        return pd.DataFrame()

    # Comptage des valeurs
    counts = col.value_counts(dropna=False)

    # Pourcentages
    percents = (counts / len(col) * 100).round(2)

    # DataFrame de sortie avec TES noms
    summary_df = pd.DataFrame({
        "valeur_plus_frequente": counts.index,
        "occurrences": counts.values,
        "pourcentage": percents.values
    }).sort_values(by="occurrences", ascending=False)


    # Graphique en %
    plt.figure(figsize=(8, 4))
    plt.bar(summary_df["valeur_plus_frequente"].astype(str), summary_df["pourcentage"])
    plt.title(f"Distribution (%) - {col.name}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    return summary_df


def fct_analyse_numeric_column(col, show_boxplot=True, show_histplot=True):
    """
    Analyse une seule colonne numérique (pandas.Series)
    """

    if col.empty:
        print("⚠️ Colonne vide, aucune analyse possible.")
        return pd.DataFrame()

    clean_col = col.dropna()
    nb_na = col.isna().sum()
    tx_remplissage = (col.notna().sum() / len(col)) * 100

    summary_df = pd.DataFrame([{
        "colonne": col.name,
        "type_exact": str(col.dtype),
        "nb_valeurs_uniques": col.nunique(),
        "min": clean_col.min() if not clean_col.empty else None,
        "max": clean_col.max() if not clean_col.empty else None,
        "moyenne": round(clean_col.mean(), 2) if not clean_col.empty else None,
        "mediane": round(clean_col.median(), 2) if not clean_col.empty else None,
        "ecart_type": round(clean_col.std(), 2) if not clean_col.empty else None,
        "tx_remplissage": round(tx_remplissage, 2),
        "nb_na": nb_na
    }])
    # Histogramme
    if show_histplot and not clean_col.empty:
        plt.figure(figsize=(6, 4))
        sns.histplot(clean_col, bins=50, kde=True, color="salmon")
        plt.title(f"Histogramme - {col.name}")
        plt.xlabel(col.name)
        plt.ylabel("Fréquence")
        plt.tight_layout()
        plt.show()

    # Boxplot
    if show_boxplot and not clean_col.empty:
        plt.figure(figsize=(6, 4))
        sns.boxplot(y=clean_col, color="skyblue")
        plt.title(f"Boxplot - {col.name}")
        plt.ylabel(col.name)
        plt.tight_layout()
        plt.show()
    return summary_df
