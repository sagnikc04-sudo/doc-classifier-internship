import { useEffect, useState } from "react";

const API_BASE = "http://127.0.0.1:8000";

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function fetchHistory() {
    try {
      const res = await fetch(`${API_BASE}/predictions?limit=10`);
      if (!res.ok) return;
      const data = await res.json();
      setHistory(data);
    } catch (err) {
      console.error("Failed to fetch prediction history:", err);
    }
  }

  useEffect(() => {
    fetchHistory();
  }, []);

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function handleFileChange(e) {
    setError("");
    setResult(null);
    const selected = e.target.files?.[0] || null;
    setFile(selected);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);

    if (!file) {
      setError("Please select a .jpg, .jpeg, or .png document image.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();

      if (!res.ok) {
        setError(data.detail || "Prediction failed.");
        return;
      }

      setResult(data);
      await fetchHistory();
    } catch {
      setError(
        "Could not reach backend API. Make sure Uvicorn is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <main
      style={{
        maxWidth: "720px",
        margin: "40px auto",
        padding: "0 16px",
        fontFamily: "sans-serif",
      }}
    >
      <h1>Document Classifier</h1>

      <section
        style={{
          border: "1px solid #d1d5db",
          borderRadius: "8px",
          padding: "20px",
          marginBottom: "24px",
        }}
      >
        <form onSubmit={handleSubmit}>
          <input
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={handleFileChange}
          />

          {previewUrl && (
            <div style={{ marginTop: "12px" }}>
              <img
                src={previewUrl}
                alt="Document preview"
                style={{
                  maxWidth: "260px",
                  maxHeight: "200px",
                  borderRadius: "6px",
                  border: "1px solid #e5e7eb",
                }}
              />
            </div>
          )}

          <div style={{ marginTop: "12px" }}>
            <button type="submit" disabled={loading || !file}>
              {loading ? "Classifying..." : "Classify Document"}
            </button>
          </div>

          {error && (
            <p style={{ color: "#b91c1c", marginTop: "10px" }}>{error}</p>
          )}
        </form>

        {result && (
          <div
            style={{
              marginTop: "18px",
              paddingTop: "14px",
              borderTop: "1px solid #e5e7eb",
            }}
          >
            <h3>Prediction Result</h3>
            <p>
              <strong>File:</strong> {result.filename}
            </p>
            <p>
              <strong>Predicted Class:</strong> {result.predicted_class}
            </p>
            <p>
              <strong>Confidence:</strong>{" "}
              {(result.confidence_score * 100).toFixed(2)}%
            </p>
          </div>
        )}
      </section>

      <section
        style={{
          border: "1px solid #d1d5db",
          borderRadius: "8px",
          padding: "20px",
        }}
      >
        <h3>Recent Predictions</h3>
        {history.length === 0 ? (
          <p style={{ color: "#6b7280" }}>No predictions logged yet.</p>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                <th
                  style={{
                    textAlign: "left",
                    padding: "8px",
                    borderBottom: "1px solid #e5e7eb",
                  }}
                >
                  ID
                </th>
                <th
                  style={{
                    textAlign: "left",
                    padding: "8px",
                    borderBottom: "1px solid #e5e7eb",
                  }}
                >
                  Filename
                </th>
                <th
                  style={{
                    textAlign: "left",
                    padding: "8px",
                    borderBottom: "1px solid #e5e7eb",
                  }}
                >
                  Class
                </th>
                <th
                  style={{
                    textAlign: "left",
                    padding: "8px",
                    borderBottom: "1px solid #e5e7eb",
                  }}
                >
                  Confidence
                </th>
              </tr>
            </thead>
            <tbody>
              {history.map((item) => (
                <tr key={item.id}>
                  <td
                    style={{
                      padding: "8px",
                      borderBottom: "1px solid #f3f4f6",
                    }}
                  >
                    {item.id}
                  </td>
                  <td
                    style={{
                      padding: "8px",
                      borderBottom: "1px solid #f3f4f6",
                    }}
                  >
                    {item.filename}
                  </td>
                  <td
                    style={{
                      padding: "8px",
                      borderBottom: "1px solid #f3f4f6",
                    }}
                  >
                    {item.predicted_class}
                  </td>
                  <td
                    style={{
                      padding: "8px",
                      borderBottom: "1px solid #f3f4f6",
                    }}
                  >
                    {(item.confidence_score * 100).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}