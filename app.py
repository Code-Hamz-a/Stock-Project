import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from keras.models import load_model
import streamlit as st


model = load_model('C:\\Users\\UAE\\Stock Predictions Model.keras')

st.header('Stock Price Prediction App')

Stock = st.text_input('Enter Stock Symbol', 'GOOG')
start_Date = '2015-01-01'
end_date = '2025-12-21'

data = yf.download(Stock, start_Date, end_date)

st.subheader('Stock Data from 2015 to 2025')
st.write(data)

data_train = pd.DataFrame(data.Close[0: int(len(data)*0.8)])
data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))


pass_100_days = data_train.tail(100)
data_test = pd.concat([pass_100_days, data_test], ignore_index=True)
data_test_scale = scaler.fit_transform(data_test)

st.subheader('Price VS MA50')
ma_50_days = data.Close.rolling(50).mean()
fig1 = plt.figure(figsize=(12,6))
plt.plot(data.Close, 'g',)
plt.plot(ma_50_days, 'r',)
plt.show()
st.pyplot(fig1)


st.subheader('Price VS MA50 VS 100 Days')
ma_50_days = data.Close.rolling(50).mean()
ma_100_days = data.Close.rolling(100).mean()
fig2 = plt.figure(figsize=(12,6))
plt.plot(data.Close, 'g',)
plt.plot(ma_50_days, 'r',)
plt.plot(ma_100_days, 'b',)
plt.show()
st.pyplot(fig2)

st.subheader('Price VS MA100 VS 200 Days')
ma_200_days = data.Close.rolling(200).mean()
fig3 = plt.figure(figsize=(12,6))
plt.plot(data.Close, 'g',)
plt.plot(ma_100_days, 'r',)
plt.plot(ma_200_days, 'b',)
plt.show()
st.pyplot(fig3)


x = []
y = []
for i in range(100, data_test_scale.shape[0]):
    x.append(data_test_scale[i-100:i])
    y.append(data_test_scale[i, 0])


x,y = np.array(x), np.array(y)

predict = model.predict(x)

scale = 1/scaler.scale_[0]
predict = predict*scale

y = y*scale


st.subheader('Original Price VS Predicted Price')
ma_200_days = data.Close.rolling(200).mean()
fig4 = plt.figure(figsize=(12,6))
plt.plot(predict, 'r', label='Predicted Price')
plt.plot(y, 'g', label='Original Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Stock Price Prediction')
plt.legend()
plt.show()
st.pyplot(fig4)