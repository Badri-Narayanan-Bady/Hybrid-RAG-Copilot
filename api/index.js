import handler from '../server/dist-api/index.mjs';

export const config = {
  api: {
    bodyParser: false,
  },
};

export default handler;
