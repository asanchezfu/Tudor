import pandas as pd
import numpy as np

def create_features(df):
    """
    Crea características generales para análisis de fútbol.
    
    Características implementadas:
    - AvG: Promedio general de goles a favor
    - AvG_L5: Promedio de goles a favor en los últimos cinco partidos
    - Winrate: Promedio de victorias en los últimos cinco partidos
    - GD: Diferencia de gol (últimos cinco partidos)
    - AvS: Promedio de tiros a favor
    - AvST: Tiros a puerta a favor
    - AvSA: Promedio de tiros en contra
    - AvSAT: Promedio de tiros a puerta en contra
    """
    # Asegurar que la fecha esté en formato datetime
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['date', 'Time']).reset_index(drop=True)
    
    # Inicializar columnas para características generales
    feature_columns = [
        'Home_AvG', 'Home_AvG_L5', 'Home_Winrate', 'Home_GD', 
        'Home_AvS', 'Home_AvST', 'Home_AvSA', 'Home_AvSAT',
        'Away_AvG', 'Away_AvG_L5', 'Away_Winrate', 'Away_GD',
        'Away_AvS', 'Away_AvST', 'Away_AvSA', 'Away_AvSAT'
    ]
    
    # Inicializar todas las columnas con NaN
    for col in feature_columns:
        df[col] = np.nan
    
    # Procesar cada partido
    for idx, row in df.iterrows():
        home_team = row['HomeTeam']
        away_team = row['AwayTeam']
        
        # Obtener historial de partidos anteriores para cada equipo
        home_history = get_team_history(df, home_team, idx)
        away_history = get_team_history(df, away_team, idx)
        
        # Calcular características para el equipo local
        calculate_team_features(df, idx, home_history, 'Home')
        
        # Calcular características para el equipo visitante  
        calculate_team_features(df, idx, away_history, 'Away')
    
    return df

def get_team_history(df, team, current_idx):
    """
    Obtiene el historial de partidos de un equipo antes del partido actual.
    """
    # Filtrar partidos anteriores donde el equipo participó
    team_matches = df[(df.index < current_idx) & 
                     ((df['HomeTeam'] == team) | (df['AwayTeam'] == team))].copy()
    
    if len(team_matches) == 0:
        return pd.DataFrame()
    
    # Agregar información sobre si el equipo jugó en casa o fuera
    team_matches['IsHome'] = team_matches['HomeTeam'] == team
    team_matches['TeamGoalsFor'] = np.where(team_matches['IsHome'], 
                                           team_matches['FTHG'], 
                                           team_matches['FTAG'])
    team_matches['TeamGoalsAgainst'] = np.where(team_matches['IsHome'], 
                                               team_matches['FTAG'], 
                                               team_matches['FTHG'])
    team_matches['TeamShots'] = np.where(team_matches['IsHome'], 
                                        team_matches['HS'], 
                                        team_matches['AS'])
    team_matches['TeamShotsOnTarget'] = np.where(team_matches['IsHome'], 
                                                team_matches['HST'], 
                                                team_matches['AST'])
    team_matches['TeamShotsAgainst'] = np.where(team_matches['IsHome'], 
                                               team_matches['AS'], 
                                               team_matches['HS'])
    team_matches['TeamShotsOnTargetAgainst'] = np.where(team_matches['IsHome'], 
                                                       team_matches['AST'], 
                                                       team_matches['HST'])
    team_matches['TeamWin'] = np.where(team_matches['IsHome'], 
                                      team_matches['FTR'] == 'H', 
                                      team_matches['FTR'] == 'A')
    team_matches['TeamGD'] = team_matches['TeamGoalsFor'] - team_matches['TeamGoalsAgainst']
    
    # PRINT FOR MANCHESTER CITY
    if team == 'Manchester City':
        print(f"\n🔍 MANCHESTER CITY - Partido #{current_idx}")
        print(f"📊 Total partidos anteriores: {len(team_matches)}")
        if len(team_matches) > 0:
            print("\n📋 TEAM_MATCHES (historial completo):")
            print(team_matches[['date', 'HomeTeam', 'AwayTeam', 'IsHome', 'TeamGoalsFor', 
                               'TeamGoalsAgainst', 'TeamWin', 'TeamGD']].to_string(index=False))
    
    return team_matches.sort_values('date')

def calculate_team_features(df, idx, team_history, prefix):
    """
    Calcula todas las características para un equipo específico.
    """
    if len(team_history) == 0:
        return
    
    # Obtener información del partido actual para verificar el equipo
    current_row = df.iloc[idx]
    current_team = current_row['HomeTeam'] if prefix == 'Home' else current_row['AwayTeam']
    
    # Últimos 5 partidos
    last_5 = team_history.tail(5) if len(team_history) >= 5 else team_history
    
    # PRINT FOR MANCHESTER CITY
    if current_team == 'Manchester City':
        print(f"\n📈 LAST_5 para Manchester City (partido #{idx}):")
        if len(last_5) > 0:
            print(last_5[['date', 'HomeTeam', 'AwayTeam', 'IsHome', 'TeamGoalsFor', 
                         'TeamGoalsAgainst', 'TeamWin', 'TeamGD']].to_string(index=False))
        else:
            print("No hay partidos en last_5")
        
        print(f"\n🧮 Cálculos para Manchester City:")
        print(f"   - Total partidos: {len(team_history)}")
        print(f"   - Partidos last_5: {len(last_5)}")
        print(f"   - AvG: {team_history['TeamGoalsFor'].mean():.2f}")
        if len(team_history) >= 5:
            print(f"   - AvG_L5: {last_5['TeamGoalsFor'].mean():.2f}")
            print(f"   - Winrate: {last_5['TeamWin'].mean():.2f}")
            print(f"   - GD: {last_5['TeamGD'].sum()}")
        print("=" * 50)
    
    # 1. AvG: Promedio general de goles a favor (todos los partidos)
    df.loc[idx, f'{prefix}_AvG'] = team_history['TeamGoalsFor'].mean()
    
    # 2. AvG_L5: Promedio de goles a favor en los últimos cinco partidos
    if len(team_history) >= 5:
        df.loc[idx, f'{prefix}_AvG_L5'] = last_5['TeamGoalsFor'].mean()
    else:
        df.loc[idx, f'{prefix}_AvG_L5'] = np.nan
    
    # 3. Winrate: Promedio de victorias en los últimos cinco partidos
    if len(team_history) >= 5:
        df.loc[idx, f'{prefix}_Winrate'] = last_5['TeamWin'].mean()
    else:
        df.loc[idx, f'{prefix}_Winrate'] = np.nan
    
    # 4. GD: Suma de diferencia de gol de los últimos cinco partidos
    if len(team_history) >= 5:
        df.loc[idx, f'{prefix}_GD'] = last_5['TeamGD'].sum()
    else:
        df.loc[idx, f'{prefix}_GD'] = np.nan
    
    # 5. AvS: Promedio de tiros a favor (todos los partidos)
    df.loc[idx, f'{prefix}_AvS'] = team_history['TeamShots'].mean()
    
    # 6. AvST: Promedio de tiros a puerta a favor (todos los partidos)
    df.loc[idx, f'{prefix}_AvST'] = team_history['TeamShotsOnTarget'].mean()
    
    # 7. AvSA: Promedio de tiros en contra (todos los partidos)
    df.loc[idx, f'{prefix}_AvSA'] = team_history['TeamShotsAgainst'].mean()
    
    # 8. AvSAT: Promedio de tiros a puerta en contra (todos los partidos)
    df.loc[idx, f'{prefix}_AvSAT'] = team_history['TeamShotsOnTargetAgainst'].mean()

def main():
    """
    Función principal para ejecutar el feature engineering.
    """
    print("🏈 Iniciando Feature Engineering para Análisis de Fútbol")
    print("=" * 60)
    
    print("📂 Cargando datos...")
    
    # Cargar datos
    df = pd.read_csv('data/S23-24.csv')
    
    print(f"✅ Datos cargados: {len(df)} partidos")
    print(f"📅 Temporada: {df['date'].min()} a {df['date'].max()}")
    print(f"🏟️  Equipos: {len(set(df['HomeTeam'].unique()) | set(df['AwayTeam'].unique()))}")
    
    print("\n🔧 Creando características generales...")
    print("   - AvG: Promedio de goles a favor (general)")
    print("   - AvG_L5: Promedio de goles a favor (últimos 5)") 
    print("   - Winrate: Victorias últimos 5 partidos")
    print("   - GD: Diferencia de gol últimos 5")
    print("   - AvS/AvST: Estadísticas de tiros a favor")
    print("   - AvSA/AvSAT: Estadísticas de tiros en contra")
    
    # Crear características
    df_features = create_features(df)
    
    print("\n💾 Guardando archivo con características...")
    
    # Guardar resultado
    output_file = 'S23-24_features_complete.csv'
    df_features.to_csv(output_file, index=False)
    
    print(f"✅ ¡Proceso completado!")
    print(f"📄 Archivo guardado como: {output_file}")
    
    # Mostrar resumen de características creadas
    original_cols = set(['Div', 'Time', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 
                        'HTHG', 'HTAG', 'HTR', 'Referee', 'HS', 'AS', 'HST', 'AST', 
                        'HF', 'AF', 'HC', 'AC', 'HY', 'AY', 'HR', 'AR', 'date'])
    feature_cols = [col for col in df_features.columns if col not in original_cols]
    
    print(f"\n📊 Resumen:")
    print(f"   • Características creadas: {len(feature_cols)}")
    print(f"   • Columnas totales: {len(df_features.columns)}")
    
    # Mostrar algunas estadísticas
    print(f"\n🔍 Primeras 3 filas de características principales:")
    main_features = [col for col in feature_cols][:8]
    if main_features:
        print(df_features[['HomeTeam', 'AwayTeam'] + main_features].head(3).to_string(index=False))
    
    # Verificar valores nulos
    null_counts = df_features[feature_cols].isnull().sum()
    non_null_features = [col for col, count in null_counts.items() if count == 0]
    
    print(f"\n📈 Estadísticas de completitud:")
    print(f"   • Características sin valores nulos: {len(non_null_features)}/{len(feature_cols)}")
    
    if len(non_null_features) < len(feature_cols):
        print(f"   • Características con valores nulos (primeros partidos):")
        for col, count in null_counts.items():
            if count > 0:
                print(f"     - {col}: {count} valores nulos")

if __name__ == "__main__":
    main()