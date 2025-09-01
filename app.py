# 🌿 Classificador de Enfolhamento - Arquivos Completos

## 📄 ARQUIVO 1: app.py
**Salve como `app.py`:**

```python
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os
import requests
from pathlib import Path

# Configuração da página
st.set_page_config(
    page_title="🌿 Classificador de Enfolhamento",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# CSS customizado
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .result-box {
        background: #f0f8ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
    }
    .prob-bar {
        background: #e0e0e0;
        border-radius: 10px;
        height: 25px;
        margin: 5px 0;
        position: relative;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 10px;
        display: flex;
        align-items: center;
        padding-left: 10px;
        color: white;
        font-weight: bold;
    }
    .prob-alto { background: linear-gradient(90deg, #ff6b6b, #ee5a52); }
    .prob-medio { background: linear-gradient(90deg, #feca57, #ff9ff3); }
    .prob-baixo { background: linear-gradient(90deg, #48dbfb, #0abde3); }
    .download-progress {
        background: #e3f2fd;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border-left: 4px solid #2196F3;
    }
</style>
""", unsafe_allow_html=True)

def download_model_from_gdrive(file_id, destination):
    """Baixa modelo do Google Drive com barra de progresso"""
    if os.path.exists(destination):
        return True
    
    # URL direta do Google Drive
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    
    try:
        # Container para progress
        progress_container = st.container()
        
        with progress_container:
            st.markdown("""
            <div class="download-progress">
                <h4>📥 Baixando modelo do Google Drive...</h4>
                <p>⏳ Primeira execução - pode levar 2-3 minutos</p>
                <p>📊 Tamanho: ~130MB</p>
            </div>
            """, unsafe_allow_html=True)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
        
        # Fazer request
        session = requests.Session()
        response = session.get(url, stream=True)
        
        # Verificar se precisa confirmar download (arquivos grandes)
        if "confirm=" in response.text:
            # Extrair token de confirmação
            for line in response.text.splitlines():
                if "confirm=" in line:
                    confirm_token = line.split("confirm=")[1].split("&")[0].split('"')[0]
                    break
            
            # Nova URL com confirmação
            url = f"https://drive.google.com/uc?export=download&confirm={confirm_token}&id={file_id}"
            response = session.get(url, stream=True)
        
        response.raise_for_status()
        
        # Obter tamanho total se disponível
        total_size = int(response.headers.get('content-length', 0))
        
        # Download com progresso
        with open(destination, 'wb') as f:
            downloaded = 0
            chunk_size = 8192
            
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    
                    # Atualizar progresso
                    if total_size > 0:
                        progress = min(downloaded / total_size, 1.0)
                        progress_bar.progress(progress)
                        status_text.text(f"Baixado: {downloaded / 1024 / 1024:.1f} MB / {total_size / 1024 / 1024:.1f} MB")
                    else:
                        # Se não souber o tamanho total
                        status_text.text(f"Baixado: {downloaded / 1024 / 1024:.1f} MB")
        
        # Limpar interface de download
        progress_container.empty()
        st.success("✅ Modelo baixado e salvo com sucesso!")
        st.rerun()  # Recarregar app para usar o modelo
        
        return True
        
    except Exception as e:
        st.error(f"❌ Erro ao baixar modelo: {e}")
        st.info("""
        **Possíveis soluções:**
        1. Verifique sua conexão com a internet
        2. Tente novamente em alguns minutos
        3. Verifique se o arquivo está público no Google Drive
        """)
        return False

# Cache do modelo para carregar apenas uma vez
@st.cache_resource
def load_model():
    """Carrega o modelo uma única vez"""
    model_path = 'modelo_enfolhamento.keras'
    
    # ID do seu modelo no Google Drive
    GOOGLE_DRIVE_FILE_ID = "1lZPAub6g6T_14rkjTDrSjyQtvXRtPXJE"
    
    # Se modelo não existe, tentar baixar do Google Drive
    if not os.path.exists(model_path):
        st.info("🔄 Modelo não encontrado. Iniciando download...")
        if not download_model_from_gdrive(GOOGLE_DRIVE_FILE_ID, model_path):
            return None
    
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Erro ao carregar modelo: {e}")
        # Se der erro, deletar arquivo e tentar baixar novamente
        if os.path.exists(model_path):
            os.remove(model_path)
            st.info("🔄 Tentando baixar modelo novamente...")
            st.rerun()
        return None

# Configurações
IMG_SIZE = (224, 224)
CLASS_NAMES = ["Alto_enfolhamento", "Baixo_enfolhamento", "Medio_enfolhamento"]

def preprocess_image(image):
    """Preprocessa a imagem para o modelo"""
    # Redimensionar
    img_resized = image.resize(IMG_SIZE)
    
    # Converter para RGB se necessário
    if img_resized.mode != 'RGB':
        img_resized = img_resized.convert('RGB')
    
    # Converter para array numpy
    img_array = np.array(img_resized, dtype=np.float32)
    
    # Normalizar (0-255 para 0-1)
    img_array = img_array / 255.0
    
    # Adicionar dimensão do batch
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

# Interface principal
def main():
    # Cabeçalho
    st.markdown("""
    <div class="main-header">
        <h1>🌿 Classificador de Enfolhamento</h1>
        <p>Faça upload de uma imagem para classificar o nível de enfolhamento</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Carregar modelo
    modelo = load_model()
    
    if modelo is None:
        st.error("❌ Não foi possível carregar o modelo.")
        st.stop()
    
    st.success("✅ Modelo carregado e pronto para uso!")
    
    # Upload de arquivo
    uploaded_file = st.file_uploader(
        "Escolha uma imagem...",
        type=['jpg', 'jpeg', 'png'],
        help="Formatos aceitos: JPG, JPEG, PNG"
    )
    
    if uploaded_file is not None:
        # Mostrar imagem original
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📸 Imagem Original")
            st.image(image, use_column_width=True)
        
        with col2:
            st.subheader("🔍 Análise")
            
            with st.spinner("Processando..."):
                try:
                    # Preprocessar imagem
                    img_array = preprocess_image(image)
                    
                    # Fazer predição
                    predictions = modelo.predict(img_array, verbose=0)
                    predicted_class = np.argmax(predictions, axis=1)[0]
                    confidence = float(np.max(predictions))
                    
                    # Resultado principal
                    class_name = CLASS_NAMES[predicted_class].replace('_', ' ')
                    st.markdown(f"""
                    <div class="result-box">
                        <h3>🎯 Resultado: {class_name}</h3>
                        <h4>🎲 Confiança: {confidence:.2%}</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Mostrar todas as probabilidades
                    st.subheader("📊 Detalhamento das Probabilidades")
                    
                    for i, (class_name, prob) in enumerate(zip(CLASS_NAMES, predictions[0])):
                        prob_percent = prob * 100
                        
                        # Definir cor da barra
                        if 'Alto' in class_name:
                            color_class = 'prob-alto'
                        elif 'Medio' in class_name:
                            color_class = 'prob-medio'
                        else:
                            color_class = 'prob-baixo'
                        
                        # Criar barra de progresso customizada
                        st.markdown(f"""
                        <div style="margin: 10px 0;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                                <span><strong>{class_name.replace('_', ' ')}</strong></span>
                                <span><strong>{prob_percent:.1f}%</strong></span>
                            </div>
                            <div class="prob-bar">
                                <div class="prob-fill {color_class}" style="width: {prob_percent}%;">
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Interpretação do resultado
                    st.subheader("📝 Interpretação")
                    if confidence > 0.8:
                        st.success(f"🎯 **Alta confiança** na classificação como '{CLASS_NAMES[predicted_class].replace('_', ' ')}'")
                    elif confidence > 0.6:
                        st.warning(f"⚠️ **Confiança moderada** na classificação. Pode ser útil verificar manualmente.")
                    else:
                        st.error(f"❓ **Baixa confiança** na classificação. Recomenda-se análise manual.")
                        
                except Exception as e:
                    st.error(f"Erro ao processar imagem: {e}")
    
    # Informações adicionais
    with st.expander("ℹ️ Informações sobre o modelo"):
        st.write("""
        **Classes de Enfolhamento:**
        - 🔴 **Alto Enfolhamento**: Plantas com muitas folhas densamente distribuídas
        - 🟡 **Médio Enfolhamento**: Plantas com densidade moderada de folhas  
        - 🔵 **Baixo Enfolhamento**: Plantas com poucas folhas ou distribuição esparsa
        
        **Como usar:**
        1. Faça upload de uma imagem clara da planta
        2. Aguarde o processamento
        3. Veja o resultado com as probabilidades
        4. Use a interpretação para entender a confiança do modelo
        
        **Observações:**
        - Modelo baixado automaticamente do Google Drive
        - Cache local para execuções futuras
        - Tamanho do modelo: ~130MB
        """)

    # Rodapé
    st.markdown("---")
    st.markdown("**🌿 Classificador de Enfolhamento v2.0** | Desenvolvido com Streamlit + TensorFlow")

if __name__ == "__main__":
    main()
```

---

## 📄 ARQUIVO 2: requirements.txt
**Salve como `requirements.txt`:**

```
streamlit==1.28.0
tensorflow==2.13.0
numpy==1.24.3
Pillow==10.0.1
requests==2.31.0
```

---

## 📄 ARQUIVO 3: README.md
**Salve como `README.md`:**

```markdown
# 🌿 Classificador de Enfolhamento

Aplicação web para classificação automática do nível de enfolhamento em plantas usando Deep Learning.

## 🚀 Acesso Online

**🌐 [Acesse a aplicação aqui]** *(link será gerado após deploy)*

## 🎯 Funcionalidades

- 📤 Upload de imagens via interface web intuitiva
- 🤖 Classificação automática em 3 níveis:
  - 🔴 **Alto Enfolhamento**: Plantas com muitas folhas densamente distribuídas
  - 🟡 **Médio Enfolhamento**: Plantas com densidade moderada de folhas  
  - 🔵 **Baixo Enfolhamento**: Plantas com poucas folhas ou distribuição esparsa
- 📊 Visualização detalhada de probabilidades
- 📱 Interface responsiva (funciona em celulares)
- ☁️ Download automático do modelo (Google Drive)

## 🛠️ Tecnologias

- **Framework Web**: Streamlit
- **Machine Learning**: TensorFlow/Keras
- **Processamento**: NumPy, Pillow
- **Deploy**: Streamlit Community Cloud
- **Storage**: Google Drive para modelo

## 📊 Sobre o Modelo

- **Arquitetura**: Rede Neural Convolucional (CNN)
- **Input**: Imagens redimensionadas para 224x224 pixels
- **Output**: 3 classes de enfolhamento com probabilidades
- **Tamanho**: ~130MB
- **Framework**: TensorFlow 2.13

## 💻 Executar Localmente

```bash
# Clonar repositório
git clone https://github.com/SEU_USUARIO/classificador-enfolhamento.git
cd classificador-enfolhamento

# Criar ambiente virtual (recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate     # Windows

# Instalar dependências
pip install -r requirements.txt

# Executar aplicação
streamlit run app.py
```

##