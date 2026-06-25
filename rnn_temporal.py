import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. DEFINIÇÃO DA ARQUITETURA DA RNN
# ==========================================
class RecurrentNeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RecurrentNeuralNetwork, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Inicializa o estado oculto com zeros
        h0 = torch.zeros(1, x.size(0), self.hidden_size).to(x.device)
        # Passa os dados pela camada recorrente
        out, hn = self.rnn(x, h0)
        # Pega apenas a saída do último passo de tempo
        out = self.fc(out[:, -1, :])
        return out

# ==========================================
# 2. PREPARAÇÃO DOS DADOS (SÉRIE TEMPORAL)
# ==========================================
# Criando uma onda seno artificial
passos_tempo = np.linspace(0, 100, 1000)
dados = np.sin(passos_tempo)

# Função para criar janelas de tempo deslizantes
def criar_sequencias(dados, seq_length):
    X, y = [], []
    for i in range(len(dados) - seq_length):
        X.append(dados[i:(i + seq_length)])
        y.append(dados[i + seq_length])
    return np.array(X), np.array(y)

SEQ_LENGTH = 20  # Tamanho da janela de contexto
X, y = criar_sequencias(dados, SEQ_LENGTH)

# Convertendo para tensores do PyTorch
X_tensor = torch.from_numpy(X).float().unsqueeze(-1)
y_tensor = torch.from_numpy(y).float().unsqueeze(-1)

# ==========================================
# 3. HIPERPARÂMETROS E CONFIGURAÇÃO
# ==========================================
INPUT_SIZE = 1   
HIDDEN_SIZE = 32 
OUTPUT_SIZE = 1  
EPOCHS = 100
LEARNING_RATE = 0.01

modelo = RecurrentNeuralNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
criterio = nn.MSELoss()
otimizador = torch.optim.Adam(modelo.parameters(), lr=LEARNING_RATE)

# ==========================================
# 4. LOOP DE TREINAMENTO
# ==========================================
print("Iniciando o treinamento da RNN...")
modelo.train()
for epoch in range(EPOCHS):
    predicoes = modelo(X_tensor)
    loss = criterio(predicoes, y_tensor)
    
    otimizador.zero_grad()
    loss.backward()
    otimizador.step()
    
    if (epoch + 1) % 10 == 0:
        print(f'Época [{epoch+1}/{EPOCHS}], Perda (Loss): {loss.item():.6f}')

# ==========================================
# 5. AVALIAÇÃO E PLOTAGEM DO GRÁFICO
# ==========================================
print("\nTreinamento concluído! Gerando gráfico de avaliação...")
modelo.eval()
with torch.no_grad():
    previsoes_finais = modelo(X_tensor).numpy()

# Exibindo os resultados visualmente
plt.figure(figsize=(12, 5))
plt.plot(y, label='Dado Real (Seno)', color='blue')
plt.plot(previsoes_finais, label='Previsão da RNN', color='red', linestyle='--')
plt.legend()
plt.title('Performance da RNN na Previsão da Série Temporal')
plt.grid(True)
plt.show()
