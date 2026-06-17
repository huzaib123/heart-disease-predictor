# Heart Disease Predictor

## Overview
This application is a machine learning-based tool designed to assess cardiovascular risk. By evaluating a comprehensive set of clinical indicators, the predictor outputs a probability score to help identify individuals at potential risk for heart disease.

The platform provides a streamlined and modern interface, ensuring that complex medical data is processed and presented in a clear, accessible manner. 

## Technical Stack
- Frontend: HTML5, CSS3, JavaScript
- Backend: Python, Flask
- Machine Learning: XGBoost

## Features
- Real-Time Risk Assessment: Delivers an immediate probability score upon form submission.
- Advanced Predictive Modeling: Utilizes XGBoost to classify risk based on trained historical clinical data.
- Modern User Interface: Built with a high-contrast, premium aesthetic that prioritizes readability and user experience.

## How It Works
The user enters 13 critical medical data points, which include demographic information, blood pressure, cholesterol levels, electrocardiographic results, and exercise responses. The frontend sends this data asynchronously to the Flask backend, where the XGBoost model evaluates the input and returns a risk prediction. The interface then dynamically updates to reflect the results, indicating either a high or low risk categorization.

## Setup Instructions

### Backend
1. Navigate to the backend directory.
2. Install the required dependencies.
3. Run the Flask application. It will typically listen on port 5000.

### Frontend
1. Open the frontend directory.
2. Launch the `index.html` file in any modern web browser.
3. Ensure the backend server is running and accessible to properly test the prediction capabilities.

## Architecture
The system is separated into a client-side interface and a server-side prediction API. This decoupling allows the machine learning model to be updated or scaled independently from the user-facing web application.
