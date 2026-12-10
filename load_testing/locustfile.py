
import random
from locust import HttpUser, task, between


# Sample insurance-related questions
QUESTIONS = [
    "What is covered under the home insurance policy?",
    "What are the exclusions in the motor insurance policy?",
    "Does the travel policy cover medical emergencies?",
    "What is the coverage limit for personal accident insurance?",
    "Which countries are included in the travel insurance schedule?",
    "What conditions apply to motor insurance claims?",
    "What documents are required to make an insurance claim?",
    "What situations are excluded from insurance coverage?",
    "Does the policy cover accidental damage?",
    "What are the main benefits of the insurance policy?"
]


class InsuranceRAGUser(HttpUser):
    """
    Simulates users sending questions to the Insurance RAG API.
    """

    # Wait between consecutive requests
    wait_time = between(1, 3)

    @task
    def ask_insurance_question(self):
        question = random.choice(QUESTIONS)

        payload = {
            "question": question
        }

        with self.client.post(
            "/ask",
            json=payload,
            name="/ask",
            catch_response=True,
            timeout=120
        ) as response:

            if response.status_code == 200:
                try:
                    data = response.json()

                    if "answer" in data:
                        response.success()
                    else:
                        response.failure(
                            "Response does not contain an answer"
                        )

                except ValueError:
                    response.failure("Invalid JSON response")

            else:
                response.failure(
                    f"Request failed with status code "
                    f"{response.status_code}"
                )
