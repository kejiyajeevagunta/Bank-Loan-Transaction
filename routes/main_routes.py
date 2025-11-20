from flask import Blueprint, render_template, request
from datetime import datetime
from transformers import pipeline

main_bp = Blueprint("main", __name__)

# -------------------------------
# MODEL CONFIGURATION
# -------------------------------
MODEL_NAME = "fathyshalab/all-roberta-large-v1-credit_cards-4-16-5-oos"
APP_DESCRIPTION = "This model is for Loan eligibility criteria"

# Load Hugging Face model (only once)
try:
    classifier = pipeline("text-classification", model=MODEL_NAME)
    print(f"✅ Model '{MODEL_NAME}' loaded successfully.")
except Exception as e:
    print("❌ Error loading model:", e)
    classifier = None


# -------------------------------
# ROUTES
# -------------------------------
@main_bp.route("/")
def home():
    """Show the loan application form"""
    return render_template("index.html", app_description=APP_DESCRIPTION)


@main_bp.route("/check_eligibility", methods=["POST"])
def check_eligibility():
    """Process the loan application"""
    try:
        name = request.form.get("name")
        dob = request.form.get("dob")
        credit_score = int(request.form.get("credit_score"))
        salary = float(request.form.get("salary"))
        immigration = request.form.get("immigration")

        # Step 1: Validate Date of Birth (age between 18–60)
        dob_date = datetime.strptime(dob, "%Y-%m-%d")
        today = datetime.today()
        age = (today - dob_date).days // 365

        if age < 18 or age > 60:
            return render_template(
                "result.html",
                name=name,
                message=f"Sorry {name}, your age ({age}) is not eligible for a loan.",
                label="Rejected",
                score="N/A",
                app_description=APP_DESCRIPTION
            )

        # Step 2: Prepare text input for the model
        text_input = f"Credit Score: {credit_score}, Salary: {salary}, Immigration: {immigration}"

        # Step 3: Run model prediction
        if not classifier:
            return "Model not loaded properly."

        result = classifier(text_input)
        label = result[0]['label']
        score = round(result[0]['score'], 3)

        # Step 4: Business logic — combine age + LLM output
        if "eligible" in label.lower() and age >= 18 and age <= 60:
            message = f"Congratulations {name}, you are eligible for the loan!"
        else:
            message = f"Sorry {name}, you are not eligible for the loan based on current criteria."

        # Render result page
        return render_template(
            "result.html",
            name=name,
            message=message,
            label=label,
            score=score,
            app_description=APP_DESCRIPTION
        )

    except Exception as e:
        print("❌ Error:", e)
        return render_template(
            "result.html",
            name="Unknown",
            message=f"An error occurred: {str(e)}",
            label="Error",
            score="N/A",
            app_description=APP_DESCRIPTION
        )
