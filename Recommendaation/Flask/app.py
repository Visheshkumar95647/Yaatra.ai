from flask import Flask, request, jsonify
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Allow all origins (good for dev, restrict in prod)

# MongoDB connection
client = MongoClient("mongodb+srv://visheshkumar95647:7906707756@cluster0.fhxcqzq.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
db = client["places_db"]
collection = db["places"]

model = SentenceTransformer('all-MiniLM-L6-v2')

@app.route("/recommend", methods=["POST"])
def recommend_places():
    try:
        # Get data from request
        user_query = request.json.get("query", "").strip()
        num = request.json.get("num", 5)

        if not user_query:
            return jsonify({"error": "Missing query"}), 400

        try:
            num = int(num)
            if num <= 0:
                return jsonify({"error": "Number of results must be greater than 0"}), 400
        except ValueError:
            return jsonify({"error": "Invalid number of results"}), 400

        # Generate embedding for input query
        query_embedding = model.encode(user_query).tolist()

        # Vector search pipeline
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "places_index_search",
                    "path": "embedding",
                    "queryVector": query_embedding,
                    "numCandidates": 100,
                    "limit": num,
                    "similarity": "cosine"
                }
            },
            {
                "$project": {
                    "_id": 0,
                    "city": 1,
                    "summary": 1,
                    "image_url": 1
                }
            }
        ]

        results = list(collection.aggregate(pipeline))
        
        print(results)
        return jsonify({"results": results}), 200

    except Exception as e:
        print("Error:", str(e))
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
