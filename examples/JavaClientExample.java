// Minimal Java 17+ zero-dependency client for Lishu-ProtoVoice 1.0 (< 15ms real-time synthesis)
// Works cleanly inside Minecraft Forge/Fabric Mods, LibGDX, or offline Java ALife simulations!
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;

public class JavaClientExample {
    public static void main(String[] args) throws Exception {
        String json = """
            {
              "tokens": [5, 8],
              "stage": "stage1_dual_slot",
              "alphabet": 3,
              "slots": 2,
              "age": 0.62,
              "sex_timbre": 0.85,
              "tension": 0.80,
              "shiver": 0.15,
              "environment": "cave_hearth",
              "distance_m": 6.0,
              "noise_level": 0.25
            }
            """;
        HttpClient client = HttpClient.newHttpClient();
        HttpRequest req = HttpRequest.newBuilder(URI.create("http://127.0.0.1:7871/v1/speak"))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json))
                .build();
        HttpResponse<Path> resp = client.send(req, HttpResponse.BodyHandlers.ofFile(Path.of("proto_call.wav")));
        System.out.println("HTTP " + resp.statusCode() + " | synth_ms=" + resp.headers().firstValue("X-ProtoVoice-Ms").orElse("?"));
    }
}
