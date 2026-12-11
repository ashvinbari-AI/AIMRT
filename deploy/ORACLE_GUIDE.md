# Oracle Cloud var free deploy (step by step)

App 24 tas chalu rahil: sakali 8:30/9:00/9:20 la report, sandhyakali 7 la learning. PC chalu theva lagnar nahi.
Lagnara vel: sumare 1 tas (tyatla 30–40 min fakt vaat baghne).

## 0. Aadhi: code GitHub var push kara
Server code GitHub varunach ghetla jato. `git push` madhe 403 error yet asel tar aadhi to sodva
(Windows Credential Manager madhun `git:https://github.com` delete kara, mag **AshvinBari** ne login kara).

## 1. Oracle account
1. https://www.oracle.com/cloud/free/ → **Start for free**.
2. Home region: **India West (Mumbai)** kiwa **India South (Hyderabad)**. He nantar badalta yet nahi.
3. Card fakt verification sathi lagto. "Always Free" madhe rahila tar paise kat nahit.

## 2. Server (VM) banva
1. Menu → **Compute → Instances → Create instance**.
2. **Image:** Canonical **Ubuntu 24.04**.
3. **Shape:** *Change shape* → **Ampere** → `VM.Standard.A1.Flex` → **2 OCPU, 12 GB RAM** (free madhe basto).
   "Out of capacity" aala tar dusra *Availability domain* nivda kiwa thodya velane parat prayatna kara.
4. **Add SSH keys:** *Generate a key pair* → **dono keys download kara** (he harvle tar server madhe jata yenar nahi).
5. Boot volume 50–100 GB theva (200 GB paryant free). → **Create**.
6. Instance "Running" zala ki **Public IP address** copy kara.

## 3. Port 80 ani 443 ughda (Oracle chya website var)
Instance page → **Subnet** link → **Security Lists → Default Security List → Add Ingress Rules**:
- Source CIDR `0.0.0.0/0`, IP Protocol TCP, Destination port **80**
- Parat ek rule: Destination port **443**

## 4. Server madhe login (tumchya PC chya PowerShell madhun)
```
ssh -i C:\Users\itstr\Downloads\ssh-key-XXXX.key ubuntu@PUBLIC_IP
```
(Pahilya veli "yes" type kara.)

## 5. Project ani setup (server var, ekach vela)
```
git clone https://github.com/AshvinBari/indian_sharemarket_intelligence.git imi
cd imi
bash deploy/setup_oracle.sh
```
Repo private asel tar password chya jagi GitHub **Personal Access Token** dya.

Shevti asa link disel:
```
https://140-238-xx-xx.sslip.io/?token=....
```
**Ha link gupt theva.** Phone ani PC var ekda ughda; browser key lakshat theto.
Pahilya veli data ani models banayla ~30 min lagtat (tevha page var report nasel).

## Roj lagnara kaam
Kahich nahi. Sagla aaplya aap chalto.

## Navin code taklyavar update
```
cd imi && git pull && sudo docker compose -f deploy/docker-compose.oracle.yml --env-file .env up -d --build
```

## Kahi adchan aali tar
| Problem | Kay karave |
|---|---|
| Link ughdat nahi | Step 3 che rules tapasa; `sudo docker ps` madhe `imi-ai` ani `imi-caddy` "Up" aahet ka bagha |
| "Open the app with the link…" error | Token sakat link (`?token=`) parat ughda |
| App kay karto te baghayche | `sudo docker logs -f imi-ai` (baher padayla Ctrl+C) |
| Server restart zala | Kahi karu naka, app aaplya aap suru hoto |

Suraksha: `.env` file (token) kunala deu naka ani GitHub var taku naka (ti `.gitignore` madhe aahe).
