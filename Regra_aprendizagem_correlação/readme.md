 **Regra de Aprendizagem de Correlação (Supervisionada)**.

Neste exemplo, vamos treinar um único neurônio para aprender uma associação lógica simples. Note que começaremos com os pesos zerados e usaremos a fórmula da imagem **"Captura de tela 2026-07-06 092804.png"** para atualizá-los a cada iteração.

```python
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

```

### O que prestar atenção ao rodar o código:

1. **O Início:** Veja no primeiro print que `pesos` começa como `[0.0, 0.0]`.
2. **A Correlação na Prática:** Na **Iteração 1**, a entrada é `[1, 1]` e a saída desejada é `1` (todos positivos). Os neurônios responderam simultaneamente, gerando um ajuste positivo (`delta_w = [0.5, 0.5]`), o que aumentou os pesos.
3. **O Ajuste Negativo:** Na **Iteração 2**, a entrada é `[1, -1]` e a saída esperada é `-1`. Como os sinais não batem (não há correlação positiva), o ajuste calculado é negativo para o primeiro peso, diminuindo-o de volta.

Você conseguiu rodar o código por aí? Se quiser, podemos modificá-lo para fazer a rede "testar" o que aprendeu após o treino!

# xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
Explicação detalhada lilha por linha de todo o código:
# xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

Vamos dissecar o código linha por linha para você entender exatamente o papel de cada comando na simulação da Regra de Correlação.

---

### Parte 1: Preparando a Biblioteca e os Dados

```python
import numpy as np

```

* **O que faz:** Importa a biblioteca **NumPy** e dá a ela o apelido de `np`. O NumPy é a biblioteca padrão em Python para lidar com matemática, matrizes e vetores de forma rápida e eficiente.

```python
X = np.array([
    [1,  1],
    [1, -1],
    [-1, 1],
    [-1, -1]
])

```

* **O que faz:** Cria uma matriz (uma tabela) chamada `X` contendo as **entradas** da nossa rede neural.
* **Detalhe:** Cada linha representa um exemplo prático (temos 4 exemplos) e cada coluna representa uma característica (um neurônio de entrada). Usamos os valores `1` (ativo) e `-1` (inativo).

```python
d = np.array([1, -1, -1, -1])

```

* **O que faz:** Cria um vetor chamado `d` que guarda as **saídas desejadas** (o gabarito do supervisor).
* **Detalhe:** O primeiro exemplo de `X` `[1, 1]` deve dar como resultado `1`. O segundo exemplo `[1, -1]` deve dar `-1`, e assim por diante.

---

### Parte 2: Configuração Inicial da Rede

```python
pesos = np.array([0.0, 0.0])

```

* **O que faz:** Cria as conexões sinápticas iniciais da nossa rede. Como temos 2 entradas em cada exemplo, precisamos de 2 pesos.
* **Conexão com o texto:** Aqui aplicamos o conceito que você estudou: todos os pesos começam valendo exatamente **zero** (`0.0`).

```python
taxa_aprendizado = 0.5

```

* **O que faz:** Define a velocidade do aprendizado (o $\eta$ da fórmula).
* **Detalhe:** Um valor de `0.5` significa que a rede vai absorver metade do impacto da mudança a cada passo, evitando ajustes drásticos demais.

```python
iteracoes = 4

```

* **O que faz:** Cria uma variável que diz quantas vezes o nosso laço de repetição vai rodar. Como temos 4 exemplos na nossa matriz, vamos rodar 4 vezes (uma para cada exemplo).

```python
print("--- Início do Treinamento ---")
print(f"Pesos iniciais: {pesos}\n")

```

* **O que faz:** Apenas exibe mensagens informativas na tela do usuário mostrando o estado inicial dos pesos antes de o treino começar de fato.

---

### Parte 3: O Loop de Treinamento

```python
for i in range(iteracoes):

```

* **O que faz:** Inicia um laço `for`. A variável `i` vai mudar de valor a cada rodada automaticamente, assumindo os valores `0`, `1`, `2` e `3` (que são os índices dos nossos 4 exemplos).

```python
    print(f"=== Iteração {i+1} ===")

```

* **O que faz:** Imprime na tela em qual iteração estamos. Como o Python começa a contar do 0, exibimos `i+1` para que apareça "Iteração 1", "Iteração 2", etc.

```python
    entrada = X[i]

```

* **O que faz:** Extrai a linha atual da nossa matriz de entradas `X` usando o índice `i` e guarda na variável `entrada`. Na primeira iteração (`i=0`), `entrada` será `[1, 1]`.

```python
    saida_desejada = d[i]

```

* **O que faz:** Extrai a resposta correta correspondente ao exemplo atual usando o índice `i` da lista `d`. Na primeira iteração, `saida_desejada` será `1`.

```python
    delta_w = taxa_aprendizado * saida_desejada * entrada

```

* **O que faz:** Esta é a **Regra de Correlação** pura traduzida em código ($\Delta w = \eta \cdot d \cdot x$).
* **Detalhe:** O NumPy faz essa mágica de forma vetorial. Ele multiplica o número (`taxa_aprendizado * saida_desejada`) por cada elemento do vetor `entrada`. O resultado `delta_w` será um vetor com as duas variações de peso calculadas para aquele momento.

```python
    pesos_antigos = pesos.copy()

```

* **O que faz:** Tira uma "foto" dos pesos atuais e salva em `pesos_antigos`. Fazemos isso apenas para conseguir mostrar o "antes e depois" no print mais abaixo, sem interferir no cálculo.

```python
    pesos = pesos + delta_w

```

* **O que faz:** Esta é exatamente a fórmula da imagem **"Captura de tela 2026-07-06 092804.png"** ($w^{t+1} = w^t + \Delta w$). Ela pega o vetor de pesos atuais, soma com o ajuste calculado (`delta_w`) e substitui a variável `pesos` pelo novo valor atualizado.

```python
    print(f"  Entrada apresentada: {entrada}")
    print(f"  Saída esperada (d):  {saida_desejada}")
    print(f"  Ajuste calculado (Delta w): {delta_w}")
    print(f"  Pesos atualizados: {pesos_antigos} + {delta_w} -> {pesos}")
    print("-" * 35)

```

* **O que faz:** Bloco de comandos puramente visuais. Imprime no console os dados analisados na iteração e a soma matemática exata que aconteceu nos pesos para que você possa rastrear o aprendizado passo a passo. `"-" * 35` apenas desenha uma linha tracejada para separar visualmente as iterações.

---

### Parte 4: Finalização

```python
print("\n--- Treinamento Concluído ---")
print(f"Pesos finais da rede: {pesos}")

```

* **O que faz:** Após o laço `for` terminar de rodar as 4 vezes, o programa sai do bloco de repetição e imprime o veredito final: os valores definitivos das conexões sinápticas (`pesos`) que a rede descobriu através da correlação dos dados.