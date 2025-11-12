document.addEventListener("DOMContentLoaded", () => {
    const chatDiv = document.getElementById("chat");
    const userInput = document.getElementById("userInput");
    const sendBtn = document.getElementById("sendBtn");
    const warningP = document.getElementById("warning");
    const guidanceP = document.getElementById("guidance");

    // Send message to backend
    sendBtn.addEventListener("click", sendMessage);

    function addMessage(sender, text) {
        const p = document.createElement("p");
        p.className = "message " + sender;
        p.textContent = text;

        // Make message editable on click
        p.addEventListener("click", () => {
            const oldText = p.textContent;
            const input = document.createElement("input");
            input.type = "text";
            input.value = oldText;
            input.style.width = "80%";
            input.classList.add("editing");

            p.textContent = "";
            p.appendChild(input);
            input.focus();

            input.addEventListener("blur", () => {
                p.textContent = input.value || oldText;
                p.classList.remove("editing");
            });

            input.addEventListener("keydown", (e) => {
                if (e.key === "Enter") {
                    p.textContent = input.value || oldText;
                    p.classList.remove("editing");
                }
            });
        });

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
    }
});
