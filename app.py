from flask import Flask, request, render_template_string
import joblib
import numpy as np
import os

app = Flask(__name__)

# ==============================
# Load Model
# ==============================
MODEL_PATH = "adaboost_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print("Model loading error:", e)


# ==============================
# HTML + CSS
# ==============================
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>Loan Approval Prediction</title>

    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: Arial, sans-serif;
        }

        body {
            min-height: 100vh;
            background: linear-gradient(135deg, #141e30, #243b55);
            padding: 30px;
        }

        .container {
            max-width: 1050px;
            margin: auto;
        }

        .header {
            text-align: center;
            color: white;
            margin-bottom: 25px;
        }

        .header h1 {
            font-size: 38px;
            margin-bottom: 8px;
        }

        .header p {
            color: #d7e2ef;
            font-size: 16px;
        }

        .card {
            background: white;
            border-radius: 20px;
            padding: 35px;
            box-shadow: 0 15px 40px rgba(0,0,0,0.3);
        }

        .section-title {
            color: #243b55;
            margin-bottom: 20px;
            font-size: 22px;
            border-left: 5px solid #243b55;
            padding-left: 12px;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 18px;
        }

        .form-group {
            display: flex;
            flex-direction: column;
        }

        label {
            font-weight: bold;
            color: #333;
            margin-bottom: 7px;
        }

        input, select {
            padding: 13px;
            border: 1px solid #ccd3da;
            border-radius: 9px;
            font-size: 15px;
            outline: none;
            transition: 0.3s;
        }

        input:focus, select:focus {
            border-color: #243b55;
            box-shadow: 0 0 5px rgba(36,59,85,0.25);
        }

        .button-container {
            text-align: center;
            margin-top: 28px;
        }

        button {
            width: 60%;
            padding: 15px;
            border: none;
            border-radius: 10px;
            background: linear-gradient(135deg, #243b55, #141e30);
            color: white;
            font-size: 17px;
            font-weight: bold;
            cursor: pointer;
            transition: 0.3s;
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(0,0,0,0.25);
        }

        .result {
            margin-top: 25px;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            background: #eef5ff;
            color: #243b55;
        }

        .result h2 {
            margin-bottom: 8px;
        }

        .footer {
            text-align: center;
            color: #d7e2ef;
            margin-top: 20px;
            font-size: 13px;
        }

        @media(max-width: 700px) {
            body {
                padding: 15px;
            }

            .form-grid {
                grid-template-columns: 1fr;
            }

            .header h1 {
                font-size: 28px;
            }

            .card {
                padding: 22px;
            }

            button {
                width: 100%;
            }
        }
    </style>
</head>

<body>

<div class="container">

    <div class="header">
        <h1>🏦 Loan Approval Prediction</h1>
        <p>AdaBoost Machine Learning Model</p>
    </div>

    <div class="card">

        <form method="POST">

            <div class="section-title">
                Applicant Information
            </div>

            <div class="form-grid">

                <div class="form-group">
                    <label>Person Age</label>
                    <input type="number" name="person_age"
                           placeholder="Enter age" required>
                </div>

                <div class="form-group">
                    <label>Person Gender</label>
                    <select name="person_gender" required>
                        <option value="">Select Gender</option>
                        <option value="0">Female (0)</option>
                        <option value="1">Male (1)</option>
                    </select>
                </div>

                <div class="form-group">
                    <label>Person Education</label>
                    <input type="number" name="person_education"
                           placeholder="Encoded education value" required>
                </div>

                <div class="form-group">
                    <label>Annual Income</label>
                    <input type="number" step="any" name="person_income"
                           placeholder="Enter annual income" required>
                </div>

                <div class="form-group">
                    <label>Employment Experience</label>
                    <input type="number" name="person_emp_exp"
                           placeholder="Years of experience" required>
                </div>

                <div class="form-group">
                    <label>Home Ownership</label>
                    <input type="number" name="person_home_ownership"
                           placeholder="Encoded ownership value" required>
                </div>

                <div class="form-group">
                    <label>Loan Amount</label>
                    <input type="number" step="any" name="loan_amnt"
                           placeholder="Enter loan amount" required>
                </div>

                <div class="form-group">
                    <label>Loan Intent</label>
                    <input type="number" name="loan_intent"
                           placeholder="Encoded loan intent" required>
                </div>

                <div class="form-group">
                    <label>Loan Interest Rate (%)</label>
                    <input type="number" step="any" name="loan_int_rate"
                           placeholder="Example: 12.5" required>
                </div>

                <div class="form-group">
                    <label>Loan Percent Income</label>
                    <input type="number" step="any" name="loan_percent_income"
                           placeholder="Example: 0.20" required>
                </div>

                <div class="form-group">
                    <label>Credit History Length</label>
                    <input type="number" step="any"
                           name="cb_person_cred_hist_length"
                           placeholder="Years" required>
                </div>

                <div class="form-group">
                    <label>Credit Score</label>
                    <input type="number" name="credit_score"
                           placeholder="Example: 700" required>
                </div>

                <div class="form-group">
                    <label>Previous Loan Defaults</label>
                    <select name="previous_loan_defaults_on_file" required>
                        <option value="">Select</option>
                        <option value="0">No Default (0)</option>
                        <option value="1">Default (1)</option>
                    </select>
                </div>

            </div>

            <div class="button-container">
                <button type="submit">
                    🔍 Predict Loan Status
                </button>
            </div>

        </form>

        {% if prediction is not none %}
        <div class="result">

            {% if prediction == 1 %}
                <h2>✅ Loan Approved</h2>
                <p>The model predicts that the loan application is likely to be approved.</p>
            {% else %}
                <h2>❌ Loan Not Approved</h2>
                <p>The model predicts that the loan application is likely to be rejected.</p>
            {% endif %}

        </div>
        {% endif %}

    </div>

    <div class="footer">
        Powered by AdaBoost Machine Learning Model
    </div>

</div>

</body>
</html>
"""


# ==============================
# Flask Route
# ==============================
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        try:
            data = [
                float(request.form["person_age"]),
                float(request.form["person_gender"]),
                float(request.form["person_education"]),
                float(request.form["person_income"]),
                float(request.form["person_emp_exp"]),
                float(request.form["person_home_ownership"]),
                float(request.form["loan_amnt"]),
                float(request.form["loan_intent"]),
                float(request.form["loan_int_rate"]),
                float(request.form["loan_percent_income"]),
                float(request.form["cb_person_cred_hist_length"]),
                float(request.form["credit_score"]),
                float(request.form["previous_loan_defaults_on_file"])
            ]

            input_data = np.array(data).reshape(1, -1)

            prediction = int(model.predict(input_data)[0])

        except Exception as e:
            print("Prediction Error:", e)
            prediction = None

    return render_template_string(
        HTML,
        prediction=prediction
    )


# ==============================
# Run Application
# ==============================
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
