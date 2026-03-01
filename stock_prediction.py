
# STOCK PRICE PREDICTION USING LSTM


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout


# 1. Download Stock Data


stock = "AAPL"   # Change to any stock like TCS.NS, RELIANCE.NS
data = yf.download(stock, start="2015-01-01", end="2024-01-01")

data = data[['Close']]


# 2. Data Preprocessing


scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

training_data_len = int(np.ceil(len(scaled_data) * 0.8))

train_data = scaled_data[0:training_data_len, :]

x_train = []
y_train = []

for i in range(60, len(train_data)):
    x_train.append(train_data[i-60:i, 0])
    y_train.append(train_data[i, 0])

x_train, y_train = np.array(x_train), np.array(y_train)

# Reshape for LSTM
x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))


# 3. Build LSTM Model


model = Sequential()

model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
model.add(Dropout(0.2))

model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))

model.add(Dense(units=25))
model.add(Dense(units=1))

model.compile(optimizer='adam', loss='mean_squared_error')


# 4. Train Model


model.fit(x_train, y_train, batch_size=32, epochs=20)


# 5. Prepare Testing Data


test_data = scaled_data[training_data_len - 60:, :]

x_test = []
y_test = scaled_data[training_data_len:, :]

for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, 0])

x_test = np.array(x_test)
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))


# 6. Make Predictions


predictions = model.predict(x_test)
predictions = scaler.inverse_transform(predictions)

# 7. Evaluate Model


rmse = np.sqrt(np.mean((predictions - scaler.inverse_transform(y_test))**2))
print("Root Mean Squared Error:", rmse)


# 8. Plot Results


train = data[:training_data_len]
valid = data[training_data_len:]
valid['Predictions'] = predictions

plt.figure(figsize=(16,8))
plt.title('Stock Price Prediction')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.plot(train['Close'])
plt.plot(valid[['Close', 'Predictions']])
plt.legend(['Train', 'Actual', 'Predicted'], loc='lower right')
plt.show()


# 9. Predict Next Day Price


last_60_days = scaled_data[-60:]
last_60_days = np.reshape(last_60_days, (1, 60, 1))

next_day = model.predict(last_60_days)
next_day_price = scaler.inverse_transform(next_day)

print("Predicted Next Day Price:", next_day_price[0][0])