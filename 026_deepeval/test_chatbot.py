import pytest
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.models import OpenAIModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

def test_schuh_zurueckgabe():

    # Für eine Liste möglicher Parameter bei G-Eval siehe:
    # https://deepeval.com/docs/metrics-llm-evals#required-arguments
    my_metric = GEval(

        # Jede Metrik muss einen Namen haben
        name="MeineMetrik",

        # Wie soll bewertet werden?
        # Beachte Folgendes:
        # Die Formulierung des Kriteriums auf Englisch wird eine englische Begründung des Scores
        # zurückliefern.
        # Die Formulierung des Kriteriums auf Deutsch wird eine deutsche Begründung des Scores
        # zurückliefern.
        #criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
        criteria="Bestimme ob der tatsächliche Output (ACTUAL_OUTPUT) korrekt ist basierend auf " \
                 "der Information im erwarteten Output (EXPECTED_OUTPUT)",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],

        # Die Vorgehensweise zur Bewertung wird normalerweise automatisch anhand von criteria
        # bei CoT (Chain-of-Thought) vom Bewertungs-LLM selber erstellt (siehe Fig. 1 im Paper)
        # Aber: man kann diese auch überschreiben
        #evaluation_steps = ["Überprüfe, ob alle relevanten Informationen in der Ausgabe enthalten sind",
        #                    "Überprüfe, ob unnötige Informationen in der Ausgaben enthalten sind"]

        # Ab wann gilt der Test bestanden? 
        # Default ist 0.5
        #threshold=0.8,

        # Binäres Testergebnis statt Score verwenden: 1=bestanden, 0=durchgefallen        
        #strict_mode=True,
        
        # Nutzt das konfigurierte OpenAI-Modell mit dessen Standardtemperatur 1.
        # Verhindert, dass DeepEval bei neuen Reasoning-Modellen 0.0 sendet.
        model=OpenAIModel(temperature=1),
    )
    
    my_test_case = LLMTestCase(
        
        input="Was, wenn die Schuhe mir nicht passen?",

        # Hier die tatsächliche Ausgabe Ihres Modells eintragen
        #actual_output="Sie haben 30 Tage, um die Schuhe zurück zu geben.",
        #actual_output="Sie haben 30 Tage, um die Schuhe zurück zu geben und bekommen Ihr Geld komplett zurück!",
        #actual_output="Sie haben 31 Tage, um die Schuhe zurück zu geben und bekommen Ihr Geld komplett zurück!",
        actual_output="Sie haben 30 Tage, um die Schuhe zurück zu geben und bekommen Ihr Geld komplett zurück!" \
                      "Übrigens kann ich Ihnen Spaghetti Bolognese heute als Abendessen empfehlen. Sehr lecker!",
        #actual_output="Woher soll ich das wissen? Hä? Bin ich das Orakel von Delphi?",
        
        expected_output="Sie können die Schuhe innerhalb von 30 Tagen zurückgeben und erhalten Ihr Geld zurück.",
    )
    
    assert_test(my_test_case,
                [my_metric])
