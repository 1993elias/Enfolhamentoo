# 🌿 Classificador de Enfolhamento

Aplicação web para classificação automática do nível de enfolhamento em
plantas usando Deep Learning.

## 🚀 Acesso Online

**🌐 \[Acesse a aplicação aqui\]** *(link será gerado após deploy)*

## 🎯 Funcionalidades

-   📤 Upload de imagens via interface web intuitiva
-   🤖 Classificação automática em 3 níveis:
    -   🔴 **Alto Enfolhamento**: Plantas com muitas folhas densamente
        distribuídas
    -   🟡 **Médio Enfolhamento**: Plantas com densidade moderada de
        folhas\
    -   🔵 **Baixo Enfolhamento**: Plantas com poucas folhas ou
        distribuição esparsa
-   📊 Visualização detalhada de probabilidades
-   📱 Interface responsiva (funciona em celulares)
-   ☁️ Download automático do modelo (Google Drive)

## 🛠️ Tecnologias

-   **Framework Web**: Streamlit
-   **Machine Learning**: TensorFlow/Keras
-   **Processamento**: NumPy, Pillow
-   **Deploy**: Streamlit Community Cloud
-   **Storage**: Google Drive para modelo

## 📊 Sobre o Modelo

-   **Arquitetura**: Rede Neural Convolucional (CNN)
-   **Input**: Imagens redimensionadas para 224x224 pixels
-   **Output**: 3 classes de enfolhamento com probabilidades
-   **Tamanho**: \~130MB
-   **Framework**: TensorFlow 2.13

## 💻 Executar Localmente

``` bash
# Clonar repositório
git clone https://github.com/SEU_USUARIO/classificador-enfolhamento.git
cd classificador-enfolhamento

# Criar ambiente virtual (recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scriptsctivate     # Windows

# Instalar dependências
pip install -r requirements.txt

# Executar aplicação
streamlit run app.py
```
