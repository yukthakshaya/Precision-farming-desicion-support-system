import string
import bcrypt
from flask import Flask, redirect, render_template, url_for, request, Markup
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, login_user, LoginManager, login_required, logout_user, current_user
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import InputRequired, Length, ValidationError
from flask_wtf import FlaskForm
from flask_bcrypt import Bcrypt
from datetime import datetime
import requests
import numpy as np
import pandas as pd
import config
import pickle
import io
import torch
from torchvision import transforms
from PIL import Image
from utils.model import ResNet9
from utils.fertilizer import fertilizer_dic
from utils.disease import disease_dic
from gtts import gTTS
import uuid

# -------------------------LOADING THE TRAINED MODELS -----------------------------------------------

# Loading crop recommendation model
crop_recommendation_model_path = 'models/RandomForest.pkl'
crop_recommendation_model = pickle.load(
    open(crop_recommendation_model_path, 'rb'))

# Loading plant disease classification model

disease_classes = ['Apple___Apple_scab',
                   'Apple___Black_rot',
                   'Apple___Cedar_apple_rust',
                   'Apple___healthy',
                   'Blueberry___healthy',
                   'Cherry_(including_sour)___Powdery_mildew',
                   'Cherry_(including_sour)___healthy',
                   'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
                   'Corn_(maize)___Common_rust_',
                   'Corn_(maize)___Northern_Leaf_Blight',
                   'Corn_(maize)___healthy',
                   'Grape___Black_rot',
                   'Grape___Esca_(Black_Measles)',
                   'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
                   'Grape___healthy',
                   'Orange___Haunglongbing_(Citrus_greening)',
                   'Peach___Bacterial_spot',
                   'Peach___healthy',
                   'Pepper,_bell___Bacterial_spot',
                   'Pepper,_bell___healthy',
                   'Potato___Early_blight',
                   'Potato___Late_blight',
                   'Potato___healthy',
                   'Raspberry___healthy',
                   'Soybean___healthy',
                   'Squash___Powdery_mildew',
                   'Strawberry___Leaf_scorch',
                   'Strawberry___healthy',
                   'Tomato___Bacterial_spot',
                   'Tomato___Early_blight',
                   'Tomato___Late_blight',
                   'Tomato___Leaf_Mold',
                   'Tomato___Septoria_leaf_spot',
                   'Tomato___Spider_mites Two-spotted_spider_mite',
                   'Tomato___Target_Spot',
                   'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
                   'Tomato___Tomato_mosaic_virus',
                   'Tomato___healthy']

# disease prediction
disease_model_path = 'models/plant_disease_model.pth'
disease_model = ResNet9(3, len(disease_classes))
disease_model.load_state_dict(torch.load(
    disease_model_path, map_location=torch.device('cpu')))
disease_model.eval()



def weather_fetch(city_name):

    api_key = config.weather_api_key
    base_url = "http://api.openweathermap.org/data/2.5/weather?"

    complete_url = base_url + "appid=" + api_key + "&q=" + city_name

    response = requests.get(complete_url)

    if response.status_code != 200:
        print("Weather API request failed")
        return None

    data = response.json()

    if data.get("cod") != 200:
        print("City not found:", city_name)
        return None

    main = data["main"]

    temperature = round(main["temp"] - 273.15, 2)
    humidity = main["humidity"]

    return temperature, humidity
def predict_image(img, model=disease_model):
    """
    Transforms image to tensor and predicts disease label
    :params: image
    :return: prediction (string)
    """
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.ToTensor(),
    ])
    image = Image.open(io.BytesIO(img)).convert('RGB')
    img_t = transform(image)
    img_u = torch.unsqueeze(img_t, 0)

    # Get predictions from model
    yb = model(img_u)
    # Pick index with highest probability
    _, preds = torch.max(yb, dim=1)
    prediction = disease_classes[preds[0].item()]
    # Retrieve the class label
    return prediction

youtube_videos = {

"rice": {
    "cultivation": {
        "english": "https://www.youtube.com/embed/UbZ1D9H6wTo",
        "hindi": "https://www.youtube.com/embed/h4Y2f5K3c0Q",
        "telugu": "https://www.youtube.com/embed/qJ9nC0n8tWg",
        "tamil": "https://www.youtube.com/embed/1YyF5lS6hTQ",
        "kannada": "https://www.youtube.com/embed/akV4g5H2X0A"
    },

    "fertilizer": {
        "english": "https://www.youtube.com/embed/n7nG-gHcv4I",
        "hindi": "https://www.youtube.com/embed/kFDpRZDJ988",
        "telugu": "https://www.youtube.com/embed/E0Tw9ZwjpNI",
        "tamil": "https://www.youtube.com/embed/yzxH7pQ0t0I",
        "kannada": "https://www.youtube.com/embed/0xZm7hj_54g"
    },

    "pesticide": {
        "english": "https://www.youtube.com/embed/hPnyA7eXGrw",
        "hindi": "https://www.youtube.com/embed/IO5IG0HpPtk",
        "telugu": "https://www.youtube.com/embed/kC-p12edjPk",
        "tamil": "https://www.youtube.com/embed/IO5IG0HpPtk",
        "kannada": "https://www.youtube.com/embed/0N3T4pC0k0Q"
    }
},

"wheat": {
    "cultivation": {
        "english": "https://www.youtube.com/embed/Y2zFZp7jM6U"
    }
},

"maize": {
    "cultivation": {
        "english": "https://www.youtube.com/embed/5R1sJ7cY8pE"
    },
     "pesticide": {
        "english": "https://www.youtube.com/embed/hPnyA7eXGrw",
        "hindi": "https://www.youtube.com/embed/IO5IG0HpPtk",
        "telugu": "https://www.youtube.com/embed/kC-p12edjPk",
        "tamil": "https://www.youtube.com/embed/IO5IG0HpPtk",
        "kannada": "https://www.youtube.com/embed/0N3T4pC0k0Q"
    }
      
},

"cotton": {
    "cultivation": {
        "english": "https://www.youtube.com/embed/7D3N0vR3x7M"
    }
},

"coffee": {
    "cultivation": {
        "english": "https://www.youtube.com/embed/0jIeCAOkgcQ"
    }
},

"mango": {},
"apple": {

    "cultivation": {
        "english": "https://www.youtube.com/embed/7nJb7dH4hU0",
        "hindi": "https://www.youtube.com/embed/qZ9m2n9g9eU",
        "telugu": "https://www.youtube.com/embed/0C1VhO0s0IM",
        "tamil": "https://www.youtube.com/embed/6y1T9o4cV5M",
        "kannada": "https://www.youtube.com/embed/2n8n4y7v5nQ"
    },

    "fertilizer": {
        "english": "https://www.youtube.com/embed/2tF7cU6zj6I",
        "hindi": "https://www.youtube.com/embed/YKXh3wH5x9M",
        "telugu": "https://www.youtube.com/embed/Xe0l2X7oYkQ",
        "tamil": "https://www.youtube.com/embed/Fh8k4e7t7lA",
        "kannada": "https://www.youtube.com/embed/3m2b2f8s4v0"
    },

   "pesticide": {
        "english": "https://www.youtube.com/embed/hPnyA7eXGrw",
        "hindi": "https://www.youtube.com/embed/IO5IG0HpPtk",
        "telugu": "https://www.youtube.com/embed/kC-p12edjPk",
        "tamil": "https://www.youtube.com/embed/IO5IG0HpPtk",
        "kannada": "https://www.youtube.com/embed/0N3T4pC0k0Q"
    }

},
"coconut": {},
"kidneybeans": {

    "cultivation": {

        "english": "https://www.youtube.com/embed/7PvezpWIkdA",
        "hindi": "https://www.youtube.com/embed/ok28mGSX9-c",
        "telugu": "https://www.youtube.com/embed/FT7rv6Wd1FA",
        "tamil": "https://www.youtube.com/embed/sxS9ad32f4M"

    }

},

}

app = Flask(__name__)
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
app.config["SECRET_KEY"] = 'thisissecretkey'



login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"



@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

class User(db.Model,UserMixin):
    id = db.Column(db.Integer,primary_key=True)
    username = db.Column(db.String(20), nullable=False, unique=True)
    password = db.Column(db.String(80), nullable=False)

class UserAdmin(db.Model,UserMixin):
    id = db.Column(db.Integer,primary_key=True)
    username = db.Column(db.String(20), nullable=False, unique=True)
    password = db.Column(db.String(80), nullable=False)

class RegisterForm(FlaskForm):
    username=StringField(validators=[InputRequired(),Length(min=5,max=20)],render_kw={"placeholder":"username"})
    password=PasswordField(validators=[InputRequired(),Length(min=5,max=20)],render_kw={"placeholder":"password"})
    submit = SubmitField("Register")

    def validate_username(self, username):
        existing_user_username = User.query.filter_by(username=username.data).first()
        if existing_user_username:
            raise ValidationError("That username already exist. please choose different one.")

class LoginForm(FlaskForm):
    username=StringField(validators=[InputRequired(),Length(min=5,max=20)],render_kw={"placeholder":"username"})
    password=PasswordField(validators=[InputRequired(),Length(min=5,max=20)],render_kw={"placeholder":"password"})
    submit = SubmitField("Login")


class ContactUs(db.Model):
    sno = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), nullable=False)
    email = db.Column(db.String(500), nullable=False)
    text = db.Column(db.String(900), nullable=False)
    date_created = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"{self.sno} - {self.title}"


@app.route("/")
def hello_world():
    return render_template("index.html")
    

@app.route("/aboutus")
def aboutus():
    return render_template("aboutus.html")

@app.route("/contact", methods=['GET', 'POST'])
def contact():
    if request.method=='POST':
        name = request.form['name']
        email = request.form['email']
        text = request.form['text']
        contacts = ContactUs(name=name, email=email, text=text)
        db.session.add(contacts)
        db.session.commit()
    
    return render_template("contact.html")

@app.route("/login", methods=['GET', 'POST'])
def login():
    form = LoginForm()
    if current_user.is_authenticated:
         return redirect(url_for('dashboard'))

    elif form.validate_on_submit():
        user = User.query.filter_by(username=form.username.data).first()
        if user:
            if bcrypt.check_password_hash(user.password,form.password.data):
                login_user(user)
                return redirect(url_for('dashboard'))

    return render_template("login.html", form=form)

@ app.route('/dashboard',methods=['GET', 'POST'])
@login_required
def dashboard():
    title = 'dashboard'
    return render_template('dashboard.html',title=title)

@ app.route('/logout',methods=['GET', 'POST'])
@login_required
def logout():
    logout_user()
    return redirect(url_for('hello_world'))


@app.route("/signup",methods=['GET', 'POST'])
def signup():
    form = RegisterForm()

    if form.validate_on_submit():
        hashed_password = bcrypt.generate_password_hash(form.password.data)
        new_user = User(username=form.username.data, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('login'))


    return render_template("signup.html", form=form)

@ app.route('/crop-recommend')
@login_required
def crop_recommend():
    title = 'crop-recommend - Crop Recommendation'
    return render_template('crop.html', title=title)

@ app.route('/fertilizer')
@login_required
def fertilizer_recommendation():
    title = '- Fertilizer Suggestion'
    return render_template('fertilizer.html', title=title)

# @app.route('/disease-predict', methods=['GET', 'POST'])
# @login_required
# def disease_prediction():
#     title = '- Disease Detection'
#     return render_template('disease.html', title=title)

@app.route('/disease-predict', methods=['GET', 'POST'])
@login_required
def disease_prediction():
    title = '- Disease Detection'

    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('disease.html', title=title)
        file = request.files.get('file')
        if file.filename == '':
            return render_template('disease.html', title=title)
        try:
            img = file.read()
            print("File received")

            prediction = predict_image(img)

            print("Prediction raw:", prediction) 
            if prediction in disease_dic:
                result = disease_dic[prediction]
            else:
                result = "Disease not found"
            crop_name = prediction.split("___")[0].lower()

            language = request.form.get("language", "english")

            crop_videos = youtube_videos.get(crop_name, {})

            pesticide_video = crop_videos.get("pesticide", {}).get(language, "")

            return render_template(
                'disease-result.html',
                 prediction=result,
                 pesticide_video=pesticide_video,
                 title=title
    )
        except Exception as e:
            print("ERROR OCCURRED:", e)   # VERY IMPORTANT
            return render_template(
                 'disease-result.html',
                 prediction=str(e),
                 title=title
    )
    return render_template('disease.html', title=title)
            


# ===============================================================================================

# RENDER PREDICTION PAGES

# render crop recommendation result page


@app.route('/crop-predict', methods=['POST'])
def crop_prediction():
    title = '- Crop Recommendation'

    if request.method == 'POST':

        N = int(request.form['nitrogen'])
        P = int(request.form['phosphorous'])
        K = int(request.form['pottasium'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])
        city = request.form.get("city")

        weather = weather_fetch(city)

        # If weather API fails
        if weather is None:
            return render_template(
                'try_again.html',
                title=title,
                message="Weather data not found. Please enter a valid city."
            )

        temperature, humidity = weather

        data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        my_prediction = crop_recommendation_model.predict(data)
        final_prediction = my_prediction[0]

      # get selected language from form
        language = request.form.get("language", "english")

# get videos for predicted crop
        crop_videos = youtube_videos.get(final_prediction.lower(), {})

# get cultivation video
        cultivation_video = crop_videos.get("cultivation", {}).get(language, "")
        return render_template(
            'crop-result.html',
             prediction=final_prediction,
             cultivation_video=cultivation_video,
             title=title
  )

    # fallback return (VERY IMPORTANT)
    return render_template('crop.html', title=title)

# render fertilizer recommendation result page

# render fertilizer recommendation result page


@ app.route('/fertilizer-predict', methods=['POST'])
def fert_recommend():
    title = '- Fertilizer Suggestion'

    crop_name = str(request.form['cropname']).lower()
    N = int(request.form['nitrogen'])
    P = int(request.form['phosphorous'])
    K = int(request.form['pottasium'])
    # ph = float(request.form['ph'])

    df = pd.read_csv('Data/fertilizer.csv')

    crop_name = crop_name.lower()

    crop_data = df[df['Crop'].str.lower() == crop_name]

    if crop_data.empty:
        return render_template(
            'fertilizer-result.html',
            recommendation="Crop not found in database",
            title=title
    )

    nr = crop_data['N'].iloc[0]
    pr = crop_data['P'].iloc[0]
    kr = crop_data['K'].iloc[0]

    n = nr - N
    p = pr - P
    k = kr - K
    temp = {abs(n): "N", abs(p): "P", abs(k): "K"}
    max_value = temp[max(temp.keys())]
    if max_value == "N":
        if n < 0:
            key = 'NHigh'
        else:
            key = "Nlow"
    elif max_value == "P":
        if p < 0:
            key = 'PHigh'
        else:
            key = "Plow"
    else:
        if k < 0:
            key = 'KHigh'
        else:
            key = "Klow"

    response = Markup(str(fertilizer_dic[key]))

# get selected language 
    language = request.form.get("language", "english")

# get videos for this crop
    crop_videos = youtube_videos.get(crop_name, {})

# get fertilizer video
    fertilizer_video = crop_videos.get("fertilizer", {}).get(language, "")

    return render_template(
        'fertilizer-result.html',
         recommendation=response,
         fertilizer_video=fertilizer_video,
         title=title
)


@app.route("/display")
def querydisplay():
    alltodo = ContactUs.query.all()
    return render_template("display.html",alltodo=alltodo)

@app.route("/AdminLogin", methods=['GET', 'POST'])
def AdminLogin():

    form = LoginForm()
    if current_user.is_authenticated:
         return redirect(url_for('admindashboard'))

    elif form.validate_on_submit():
        user = UserAdmin.query.filter_by(username=form.username.data).first()
        if user:
            if bcrypt.check_password_hash(user.password,form.password.data):
                login_user(user)
                return redirect(url_for('admindashboard'))

    return render_template("adminlogin.html", form=form)


    # return render_template("adminlogin.html")

@app.route("/admindashboard")
@login_required
def admindashboard():
    alltodo = ContactUs.query.all()
    alluser = User.query.all()
    return render_template("admindashboard.html",alltodo=alltodo, alluser=alluser)

@app.route("/reg",methods=['GET', 'POST'])
def reg():
    form = RegisterForm()

    if form.validate_on_submit():
        hashed_password = bcrypt.generate_password_hash(form.password.data)
        new_user = UserAdmin(username=form.username.data, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        return redirect(url_for('AdminLogin'))

    return render_template("reg.html", form=form)
@app.route("/voice", methods=["POST"])
def voice():

    try:
        text = request.form.get("text", "")
        lang = request.form.get("lang", "en")
        text = text[:400]

        supported = ["en", "hi", "te", "ta", "kn"]

        if lang not in supported:
            lang = "en"

        filename = f"voice_{uuid.uuid4().hex}.mp3"
        filepath = f"static/{filename}"

        tts = gTTS(text=text, lang=lang)

        tts.save(filepath)

        return {"audio": f"/static/{filename}"}

    except Exception as e:
        print("Voice error:", e)
        return {"audio": ""}

   
if __name__ == "__main__":
    app.run(debug=True,port=8000)
