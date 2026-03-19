import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# 1. إعدادات الصفحة والواجهة
st.set_page_config(page_title="Ali AI - Cat vs Dog", page_icon="🐾")
st.title("🐾 Ali AI: Cat vs Dog Classifier")
st.write("ارفع صورة لقطة أو كلب وسيقوم الذكاء الاصطناعي بتحليلها")

# 2. تحميل النموذج (مع خاصية التخزين المؤقت لتسريع الأداء)
@st.cache_resource
def load_my_model():
    # تأكد أن ملف cat_dog_model.h5 موجود في نفس مجلد الكود
    return tf.keras.models.load_model('cat_dog_model.h5')

try:
    model = load_my_model()
except Exception as e:
    st.error(f"خطأ: لم يتم العثور على ملف النموذج 'cat_dog_model.h5' في المجلد. {e}")

# 3. أداة رفع الصور
uploaded_file = st.file_uploader("اختر صورة من جهازك الـ ASUS...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # معالجة الصورة: تحويل لـ RGB لضمان وجود 3 قنوات ألوان (حل مشكلة الـ ValueError)
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='الصورة المرفوعة', use_container_width=True)
    
    with st.spinner('جاري التحليل...'):
        # تحضير الصورة للنموذج (الحجم 180x180)
        img_resized = image.resize((180, 180))
        img_array = np.array(img_resized)
        
        # تحويل المصفوفة لـ float32 وتقسيمها (Normalization)
        #img_array = img_array.astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # عملية التوقع
        prediction = model.predict(img_array)
        score = float(prediction[0][0])
        
        # إظهار الرقم الخام للتصحيح (Raw Score)
        st.write(f"**قيمة الثقة الخام (Raw Score):** `{score:.6f}`")
        st.divider()

        # 4. المنطق النهائي (المنطق الصحيح بناءً على تجاربنا)
        # إذا كان الرقم أكبر من 0.5 فهو كلب، أصغر هو قطة
        if score > 0.5:
            st.success(f"### النتيجة: كلب 🐶")
            st.write(f"نسبة الثقة: **{score:.2%}**")
        else:
            # حساب ثقة القطة (طرح السكور من 1)
            cat_confidence = 1 - score
            st.info(f"### النتيجة: قطة 🐱")
            st.write(f"نسبة الثقة: **{cat_confidence:.2%}**")

else:
    st.info("بانتظار رفع صورة لبدء التحليل...")

st.markdown("---")
st.caption("برمجة علي - طالب ذكاء اصطناعي")