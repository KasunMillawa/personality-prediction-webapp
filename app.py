from flask import Flask, render_template, request
import pickle
import numpy as np
import logging
import os


app = Flask(__name__)

logging.basicConfig(level=logging.DEBUG)


def load_model():
    
    candidates = [
        os.path.join('model', 'xgb_model.pkl'),
        os.path.join('model', 'xgb_model.pkl'),
        'xgb_model.pkl'
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                return pickle.load(f)
    raise FileNotFoundError("Model file not found. Place your model at one of: "
                            "'model/xgb_model.pkl', 'model/xgb_model.pkl', or './xgb_model.pkl'")


def prediction(lst):
    try:
        model = load_model()
       
        X = np.array(lst, dtype=float).reshape(1, -1)
        pred = model.predict(X)
        return pred
    except Exception as e:
        logging.error(f"Error loading model or making prediction: {e}")
        return [0]


@app.route('/', methods=['GET', 'POST'])
def index():
    pred_value = None
    user_values = {}

    if request.method == 'POST':
        try:
            
            time_spent_alone = request.form.get('Time_spent_Alone', '').strip()
            stage_fear = request.form.get('Stage_fear', 'No').strip()             
            social_event_attendance = request.form.get('Social_event_attendance', '').strip()
            going_outside = request.form.get('Going_outside', '').strip()
            drained_after_socializing = request.form.get('Drained_after_socializing', 'No').strip()  
            friends_circle_size = request.form.get('Friends_circle_size', '').strip()
            post_frequency = request.form.get('Post_frequency', '').strip()

            
            user_values = {
                'Time_spent_Alone': time_spent_alone,
                'Stage_fear': stage_fear,
                'Social_event_attendance': social_event_attendance,
                'Going_outside': going_outside,
                'Drained_after_socializing': drained_after_socializing,
                'Friends_circle_size': friends_circle_size,
                'Post_frequency': post_frequency
            }

           
            def to_float_or_default(val, default):
                try:
                    return float(val)
                except:
                    return default

            
            stage_fear_enc = 1.0 if stage_fear.lower() == 'yes' else 0.0
            drained_enc = 1.0 if drained_after_socializing.lower() == 'yes' else 0.0

           
           
            
            feature_list = [
                to_float_or_default(time_spent_alone, 0.0),
                stage_fear_enc,
                to_float_or_default(social_event_attendance, 0.0),
                to_float_or_default(going_outside, 0.0),
                drained_enc,
                to_float_or_default(friends_circle_size, 0.0),
                to_float_or_default(post_frequency, 0.0),
            ]

            logging.debug(f"Final Feature List ({len(feature_list)}): {feature_list}")

            pred = prediction(feature_list)
            try:
                pred_value = pred[0]
                
                if isinstance(pred_value, (int, float, np.integer, np.floating)):
                    pred_value = 'Extrovert' if int(round(float(pred_value))) == 1 else 'Introvert'
            except Exception as e:
                logging.error(f"Unexpected prediction format: {pred} ({e})")
                pred_value = "Prediction Error"

        except Exception as e:
            logging.exception("Error processing input")
            pred_value = "Error: Please check your inputs"

    return render_template('index.html', pred_value=pred_value, values=user_values)

if __name__ == '__main__':
    
    app.run(host='0.0.0.0', port=5000, debug=True)
