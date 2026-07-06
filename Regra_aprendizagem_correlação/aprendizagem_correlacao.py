import numpy as np

# 1. Dados de Treinamento (Aprendizado Supervisionado)
# Entradas (X): 4 exemplos com duas características cada
X = np.array([
    [1,  1],
    [1, -1],
    [-1, 1],
    [-1, -1]
])

# Saídas Desejadas (d): O valor esperado para cada entrada correspondente
d = np.array([1, -1, -1, -1])

# 2. Inicialização dos parâmetros
# Conforme o texto, os pesos começam exatamente iguais a ZERO
pesos = np.array([0.0, 0.0])
taxa_aprendizado = 0.5
iteracoes = 4

print("--- Início do Treinamento ---")
print(f"Pesos iniciais: {pesos}\n")

# 3. Ciclo de Treinamento (Iterações)
for i in range(iteracoes):
    print(f"=== Iteração {i+1} ===")
    
    # Pegamos um exemplo por vez
    entrada = X[i]
    saida_desejada = d[i]
    
    # Calculando a variação do peso (Delta w) usando a Regra de Correlação
    # Delta_w = taxa * saida_desejada * entrada
    delta_w = taxa_aprendizado * saida_desejada * entrada
    
    # Atualização dos pesos (Fórmula da imagem w_novo = w_atual + Delta_w)
    pesos_antigos = pesos.copy()
    pesos = pesos + delta_w
    
    # Exibindo o que aconteceu na iteração
    print(f"  Entrada apresentada: {entrada}")
    print(f"  Saída esperada (d):  {saida_desejada}")
    print(f"  Ajuste calculado (Delta w): {delta_w}")
    print(f"  Pesos atualizados: {pesos_antigos} + {delta_w} -> {pesos}")
    print("-" * 35)

print("\n--- Treinamento Concluído ---")
print(f"Pesos finais da rede: {pesos}")