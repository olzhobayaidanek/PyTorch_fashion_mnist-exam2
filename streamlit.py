import streamlit as st
import requests
from PIL import Image
import io


st.title('👗 Fashion MNIST')

CLASS_NAMES = {
    0: "T-shirt/top (Футболка/Топ)",
    1: "Trouser (Брюки)",
    2: "Pullover (Пуловер)",
    3: "Dress (Платье)",
    4: "Coat (Пальто)",
    5: "Sandal (Сандалии)",
    6: "Shirt (Рубашка)",
    7: "Sneaker (Кроссовки)",
    8: "Bag (Сумка)",
    9: "Ankle boot (Ботильоны)"
}


API_URL = "http://127.0.0.1:8000/predict"

st.write("Загрузите изображение")

uploaded_file = st.file_uploader("Выберите изображение...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)


    st.image(image, caption="Загруженное изображение", width="stretch")

    st.write("")


    if st.button("Определить тип одежды", type="primary", width="content"):
        with st.spinner("Нейросеть думает..."):
            try:
                img_byte_arr = io.BytesIO()
                image.save(img_byte_arr, format=image.format if image.format else "PNG")
                img_byte_arr = img_byte_arr.getvalue()

                files = {"file": (uploaded_file.name, img_byte_arr, uploaded_file.type)}
                response = requests.post(API_URL, files=files)

                if response.status_code == 200:
                    result = response.json()
                    class_name = result.get("class_name")

                    st.success(f" **Результат распознавания:** {class_name}")
                else:
                    st.error(f"Ошибка бэкенда: {response.status_code}")

            except requests.exceptions.ConnectionError:

                st.error("❌ Не удалось подключиться к FastAPI. Убедитесь, что ваш бэкенд запущен на порту 8000.")