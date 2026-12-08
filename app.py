import joblib
import gradio as gr
cv = joblib.load('cv.pkl')
model = joblib.load('model.pkl')
def predict(headline):
  return (model.predict(cv.transform([headline]))[0])
demo = gr.Interface(fn=predict, inputs="text", outputs="text")
demo.launch(server_name = "0.0.0.0")
