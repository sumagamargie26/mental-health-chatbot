// static/script.js
document.addEventListener("DOMContentLoaded", () => {
    const chatDiv = document.getElementById("chat");
    const userInput = document.getElementById("userInput");
    const sendBtn = document.getElementById("sendBtn");
    const warningP = document.getElementById("warning");
    const guidanceP = document.getElementById("guidance");
    const ctx = document.getElementById("moodChart").getContext("2d");
    let moodChart = new Chart(ctx, {
        type: 'line',
        data: { labels: [], datasets: [{ label: 'Mood Trend', data: [], borderColor: 'blue', fill: false }] },
        options: { scales: { y: { min: -1, max: 1 } } }
    });

    sendBtn.addEventListener("click", sendMessage);

    function addMessage(sender, text) {
        const p = document.createElement("p");
        p.className = "message " + sender;
        p.textContent = `${sender}: ${text}`;
        chatDiv.appendChild(p);
        chatDiv.scrollTop = chatDiv.scrollHeight;
    }

    async function sendMessage() {
        const message = userInput.value.trim();
        if (!message) return;
        addMessage("user", message);
        userInput.value = "";

        const res = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: message, user: "student" })
        });
        const data = await res.json();
        addMessage("bot", data.response);
        warningP.textContent = data.warning;
        guidanceP.innerHTML = data.guidance;

        updateMoodChart();
    }

    async function updateMoodChart() {
        const res = await fetch("/mood_trend?user=student");
        const data = await res.json();
        moodChart.data.labels = data.timestamps;
        moodChart.data.datasets[0].data = data.sentiments.map(s => s === "positive" ? 1 : s === "negative" ? -1 : 0);
        moodChart.update();
    }
});

