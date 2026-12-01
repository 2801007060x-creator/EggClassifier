
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from pathlib import Path

# إعدادات الصفحة
st.set_page_config(
    page_title="Egg Classification",
    page_icon="🥚",
    layout="centered"
)

# مسار الموديل
 MODEL_PATH = Path(__file__).resolve().parent / "egg_model.keras"

# تحديد أسماء الفئات
# عدّل هذه القيم حسب ترتيب الفئات أثناء التدريب
CLASS_1_LABEL = "سليمة"
CLASS_0_LABEL = "مكسورة"

# تحميل الموديل مرة واحدة
@st.cache_resource
def load_model():
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError("Model file not found!")

    return tf.keras.models.load_model(MODEL_PATH)


# عنوان التطبيق
st.title("🥚 Egg Classification")
st.write("ارفع صورة البيضة لمعرفة هل هي سليمة أم مكسورة.")

st.divider()

# رفع الصورة
uploaded_file = st.file_uploader(
    "اختار صورة البيضة",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # قراءة الصورة
    image = Image.open(uploaded_file).convert("RGB")

    # عرض الصورة
    st.image(image, caption="الصورة المرفوعة", width=350)

    # زر التنبؤ
    if st.button("Predict", type="primary", use_container_width=True):

        try:
            with st.spinner("جاري تحليل الصورة..."):

                # تحميل الموديل
                model = load_model()

                # تغيير حجم الصورة
                image = image.resize((256, 256))

                # تحويل الصورة إلى Array
                img_array = np.array(image, dtype=np.float32)

                # Normalization
                img_array = img_array / 255.0

                # إضافة Batch Dimension
                img_array = np.expand_dims(img_array, axis=0)

                # Prediction
                prediction = model.predict(img_array, verbose=0)

                # استخراج الاحتمالية
                probability = float(prediction.reshape(-1)[0])

                # تحديد الفئة
                if probability >= 0.5:
                    result = CLASS_1_LABEL
                    confidence = probability
                else:
                    result = CLASS_0_LABEL
                    confidence = 1 - probability

                # عرض النتيجة
                st.divider()

                if result == "سليمة":
                    st.success("✅ البيضة سليمة")
                else:
                    st.error("❌ البيضة مكسورة")

                st.subheader(f"النتيجة: {result}")

                st.metric(
                    label="Confidence",
                    value=f"{confidence * 100:.2f}%"
                )

        except Exception as e:
            st.error(f"حدث خطأ: {e}")
